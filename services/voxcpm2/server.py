"""VoxCPM2 streaming TTS server.

POST /tts_stream  JSON {"text", "voice_id", "cfg_value"=2.0, "inference_timesteps"=10,
                        "prefill_chunks"=2}
                  -> PCM16 mono at the model rate (48 kHz), streamed as generated
                     (header X-Sample-Rate)
GET  /voices      -> {"voices": [{"id", "description", "kind"}]}
GET  /health      -> {"ok": bool, "sample_rate"}  (503 until ready)

Voices:
  clone:<name>    /voices/<name>.wav + <name>.txt: "ultimate cloning" (the clip
                  as both continuation prompt and reference, with its transcript),
                  prompt cache built once at start-up
  design:<desc>   voice design: "(desc)" prefixed to the text
  default         the model's own voice
"""

import asyncio
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

MODEL = os.getenv("VOXCPM_MODEL", "openbmb/VoxCPM2")
VOICES_DIR = Path(os.getenv("VOXCPM_VOICES", "/voices"))
# torch.compile is off by default: on GB10 the compiled model runs at 1.31x real time,
# eager at 0.81x (measured on the her clone, 10 timesteps).
OPTIMIZE = os.getenv("VOXCPM_OPTIMIZE", "0") == "1"
DESIGNS = {
    "design:A young woman, warm, gentle and expressive voice": "Designed: young woman, warm",
    "design:A woman in her thirties, calm, clear and friendly voice": "Designed: woman, calm",
    "design:A man in his thirties, relaxed, friendly voice": "Designed: man, relaxed",
}

_model = None
_ready = False
_rate = 0
_caches: dict[str, dict] = {}
_lock = threading.Lock()


def _load() -> None:
    global _model, _ready, _rate
    from voxcpm import VoxCPM

    t0 = time.perf_counter()
    model = VoxCPM.from_pretrained(hf_model_id=MODEL, load_denoiser=False, optimize=OPTIMIZE)
    tts = model.tts_model
    _rate = int(tts.sample_rate)
    print(f"VoxCPM2 loaded in {time.perf_counter() - t0:.1f}s, sample_rate={_rate}", flush=True)
    for wav in sorted(VOICES_DIR.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        text = txt.read_text().strip() if txt.exists() else None
        kwargs = {"reference_wav_path": str(wav)}
        if text:
            kwargs |= {"prompt_wav_path": str(wav), "prompt_text": text}
        _caches[f"clone:{wav.stem}"] = tts.build_prompt_cache(**kwargs)
        print(f"voice clone:{wav.stem} ready ({'ultimate' if text else 'reference only'})", flush=True)
    with _lock:
        _model = model
        for _ in _stream("Warm up the model.", "default", 2.0, 10):  # compile / warm kernels
            pass
        _ready = True
    print(f"VoxCPM2 ready; voices: {sorted(_caches) + list(DESIGNS) + ['default']}", flush=True)


def _stream(text: str, voice: str, cfg: float, steps: int):
    """Yield float32 numpy chunks. Caller holds _lock."""
    tts = _model.tts_model
    if voice.startswith("clone:"):
        if voice not in _caches:
            raise KeyError(f"unknown voice {voice!r}")
        gen = tts.generate_with_prompt_cache_streaming(
            target_text=text, prompt_cache=_caches[voice], inference_timesteps=steps,
            cfg_value=cfg, retry_badcase=False,
        )
        for chunk, *_ in gen:
            yield chunk.detach().float().cpu().numpy().reshape(-1)
        return
    if voice.startswith("design:"):
        text = f"({voice.removeprefix('design:').strip()}){text}"
    elif voice != "default":
        raise KeyError(f"unknown voice {voice!r}")
    for chunk in _model.generate_streaming(
        text=text, cfg_value=cfg, inference_timesteps=steps, normalize=False, denoise=False,
        retry_badcase=False,
    ):
        yield np.asarray(chunk, dtype=np.float32).reshape(-1)


@asynccontextmanager
def _load_or_exit() -> None:
    """GB10 sometimes refuses the KV-cache allocation at start-up (CUDA out of memory with
    plenty free); a CUDA error is sticky, so exit and let Docker restart the container."""
    try:
        _load()
    except Exception as e:  # noqa: BLE001
        print(f"VoxCPM2 failed to load: {e!r}; exiting for a restart", flush=True)
        time.sleep(5)
        os._exit(1)


async def lifespan(_app):
    threading.Thread(target=_load_or_exit, daemon=True).start()
    yield


app = FastAPI(title="voice-harness VoxCPM2 TTS", lifespan=lifespan)


@app.get("/health")
async def health():
    if not _ready:
        return JSONResponse({"ok": False}, status_code=503)
    return {"ok": True, "sample_rate": _rate, "model": MODEL}


@app.get("/voices")
async def voices():
    out = [{"id": k, "description": f"Cloned: {k.removeprefix('clone:')} (VoxCPM2)", "kind": "clone"}
           for k in sorted(_caches)]
    out += [{"id": k, "description": d, "kind": "design"} for k, d in DESIGNS.items()]
    out.append({"id": "default", "description": "VoxCPM2 default voice", "kind": "default"})
    return {"voices": out}


@app.post("/tts_stream")
async def tts_stream(request: Request):
    if not _ready:
        return JSONResponse({"error": "model loading"}, status_code=503)
    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "empty text"}, status_code=400)
    voice = str(body.get("voice_id") or "default")
    if voice.startswith("clone:") and voice not in _caches:
        return JSONResponse({"error": f"unknown voice {voice!r}"}, status_code=400)
    cfg = float(body.get("cfg_value", 2.0))
    steps = int(body.get("inference_timesteps", 10))
    prefill = int(body.get("prefill_chunks", 2))

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def produce():
        try:
            with _lock:
                t0 = time.perf_counter()
                first = None
                for chunk in _stream(text, voice, cfg, steps):
                    if first is None:
                        first = time.perf_counter() - t0
                    pcm = (np.clip(chunk, -1.0, 1.0) * 32767).astype("<i2").tobytes()
                    loop.call_soon_threadsafe(queue.put_nowait, pcm)
                print(f"tts {voice}: first chunk {first or 0:.3f}s, total {time.perf_counter() - t0:.3f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"tts failed: {e}", flush=True)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=produce, daemon=True).start()

    async def body_iter():
        # hold the first `prefill` chunks so a slow chunk early on can't starve playback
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
        for h in held:  # short text: fewer chunks than prefill
            yield h

    return StreamingResponse(body_iter(), media_type="application/octet-stream",
                             headers={"X-Sample-Rate": str(_rate), "X-Audio-Format": "s16le"})


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("LISTEN_HOST", "0.0.0.0"), port=int(os.getenv("LISTEN_PORT", "4227")))
