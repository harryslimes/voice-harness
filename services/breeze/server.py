"""Breeze TTS 2 streaming TTS server (same protocol as services/voxcpm2).

POST /tts_stream  JSON {"text", "voice_id", "prefill_chunks"=1}
                  -> PCM16 mono at 24 kHz, streamed as generated (header X-Sample-Rate)
GET  /voices      -> {"voices": [{"id", "description", "kind"}]}
GET  /health      -> {"ok": bool, "sample_rate"}  (503 until ready)

Voices:
  clone:<name>    /voices/<name>.wav + <name>.txt (Breeze needs the exact transcript;
                  clips without one are skipped). Read per request, so new clips work
                  once they appear in /voices.

Weights: BreezeBlue/Breeze-TTS-2 (bf16), with the decoder Linears swapped for the int4
build in BREEZE_INT4 (default mesmertech/Breeze-TTS-2-int4-hqq-g64; empty = bf16).
On GB10 with the maker's CUDA graphs for backbone decode and depth decoder:
bf16 1.08x real time (too slow to stream), int4 0.44x, first audio ~0.19 s, 7.2 GiB.
"""

import asyncio
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

sys.path.insert(0, "/opt/breeze")

MODEL = os.getenv("BREEZE_MODEL", "BreezeBlue/Breeze-TTS-2")
INT4 = os.getenv("BREEZE_INT4", "mesmertech/Breeze-TTS-2-int4-hqq-g64")
VOICES_DIR = Path(os.getenv("BREEZE_VOICES", "/voices"))
VARIANT = "4-bit" if INT4 else "bf16"

_rt = None
_tok = _model = _codec = None
_ready = False
_rate = 24000
_lock = threading.Lock()


def _clips() -> dict[str, Path]:
    return {f"clone:{w.stem}": w for w in sorted(VOICES_DIR.glob("*.wav")) if w.with_suffix(".txt").exists()}


def _load() -> None:
    global _rt, _tok, _model, _codec, _ready, _rate
    import torch
    from breeze_infer.runtime import load_runtime, update_generation_config_for_breeze
    from huggingface_hub import snapshot_download
    from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig
    from models.warmup_profile import load_warmup_profile

    from models import fast_streaming

    t0 = time.perf_counter()
    _tok, _model, _codec = load_runtime(Path(snapshot_download(MODEL)), device="cuda:0", attn_implementation="eager")
    update_generation_config_for_breeze(_model)
    if INT4:
        from int4 import swap_int4
        n = swap_int4(_model, Path(snapshot_download(INT4)))
        print(f"int4: {n} Linears from {INT4}", flush=True)
    print(f"Breeze loaded in {time.perf_counter() - t0:.1f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    t0 = time.perf_counter()
    _rt = FastBreezeStreamingRuntime(_model, _codec, FastStreamingConfig(
        max_new_tokens=1500, max_seq_len=2048, repetition_penalty=1.1,
        fast_backbone_decode=True, fast_depth_decoder=True), tokenizer=_tok)
    profile = load_warmup_profile(Path(fast_streaming.__file__).parents[1] / "configs" / "fast.json")
    _rt.warmup_from_profile(replace(profile, codec_chunk_frames=_rt.codec_chunk_frames))
    _rate = int(_rt.sample_rate)
    with _lock:
        clips = _clips()
        if clips:
            for _ in _stream("Warm up the model.", next(iter(clips))):
                pass
        _ready = True
    print(f"Breeze ready in {time.perf_counter() - t0:.1f}s more; voices: {sorted(clips)}", flush=True)


def _stream(text: str, voice: str):
    """Yield float32 numpy chunks. Caller holds _lock."""
    from breeze_infer.templates import get_template, prepare_inputs, select_template_name

    clip = _clips().get(voice)
    if clip is None:
        raise KeyError(f"unknown voice {voice!r}")
    req = {"id": "s", "text": text, "speaker": "S0", "ref_audio_path": str(clip),
           "ref_text": clip.with_suffix(".txt").read_text().strip()}
    inputs = prepare_inputs(_tok, _codec, _model, [req], get_template(select_template_name(req)),
                            guidance_scale=1.0, guidance_scale_ref=None, guidance_scale_ins=None)
    for chunk in _rt.iter_audio_chunks(inputs):
        yield np.asarray(chunk.audio, dtype=np.float32).reshape(-1)


def _load_or_exit() -> None:
    try:
        _load()
    except Exception as e:  # noqa: BLE001
        print(f"Breeze failed to load: {e!r}; exiting for a restart", flush=True)
        time.sleep(5)
        os._exit(1)


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load_or_exit, daemon=True).start()
    yield


app = FastAPI(title="voice-harness Breeze TTS 2", lifespan=lifespan)


@app.get("/health")
async def health():
    if not _ready:
        return JSONResponse({"ok": False}, status_code=503)
    return {"ok": True, "sample_rate": _rate, "model": MODEL, "int4": INT4 or None, "variant": VARIANT}


@app.get("/voices")
async def voices():
    return {"voices": [{"id": k, "description": f"Cloned: {k.removeprefix('clone:')} (Breeze TTS 2, {VARIANT})", "kind": "clone"}
                       for k in _clips()]}


@app.post("/tts_stream")
async def tts_stream(request: Request):
    if not _ready:
        return JSONResponse({"error": "model loading"}, status_code=503)
    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "empty text"}, status_code=400)
    voice = str(body.get("voice_id") or "")
    if voice not in _clips():
        return JSONResponse({"error": f"unknown voice {voice!r}"}, status_code=400)
    prefill = int(body.get("prefill_chunks", 1))

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def produce():
        try:
            with _lock:
                t0 = time.perf_counter()
                first, samples = None, 0
                for chunk in _stream(text, voice):
                    if first is None:
                        first = time.perf_counter() - t0
                    samples += len(chunk)
                    pcm = (np.clip(chunk, -1.0, 1.0) * 32767).astype("<i2").tobytes()
                    loop.call_soon_threadsafe(queue.put_nowait, pcm)
                total = time.perf_counter() - t0
                print(f"tts {voice}: first chunk {first or 0:.3f}s, total {total:.3f}s, "
                      f"audio {samples / _rate:.2f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"tts failed: {e!r}", flush=True)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=produce, daemon=True).start()

    async def body_iter():
        held: list[bytes] = []
        started = prefill <= 0
        while (pcm := await queue.get()) is not None:
            if started:
                yield pcm
                continue
            held.append(pcm)
            if len(held) >= prefill:
                for h in held:
                    yield h
                held, started = [], True
        for h in held:
            yield h

    return StreamingResponse(body_iter(), media_type="application/octet-stream",
                             headers={"X-Sample-Rate": str(_rate), "X-Audio-Format": "s16le"})


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("LISTEN_HOST", "0.0.0.0"), port=int(os.getenv("LISTEN_PORT", "4228")))
