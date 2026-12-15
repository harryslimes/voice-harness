"""OmniVoice TTS server, same API as services/tts (Kokoro).

POST /synthesize  JSON {"text", "voice_id", "speed"=1.0, "num_step"=OMNIVOICE_STEPS}
                  -> raw PCM16 24 kHz mono (headers X-Sample-Rate, X-Infer-Ms)
GET  /voices      -> {"voices": [{"id", "description", "kind"}]}
GET  /health      -> 200 once loaded, 503 while loading

Voices:
  clone:<name>   from /voices/<name>.wav (+ optional <name>.txt transcript);
                 encoded once, cached as /voices/<name>.pt
  <voice>@<N>    the same voice with N diffusion steps (e.g. clone:her@32)
  design:<attrs> voice design from comma-separated attributes, e.g.
                 "design:female, low pitch, british accent"
  auto           the model picks a voice
"""

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

SAMPLE_RATE = 24000
MODEL = os.getenv("OMNIVOICE_MODEL", "k2-fsa/OmniVoice")
REVISION = os.getenv("OMNIVOICE_REVISION") or None
# cuda (GB10 / NVIDIA), mps (Apple Silicon) or cpu; default: the best available.
DEVICE = os.getenv("OMNIVOICE_DEVICE") or (
    "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
FLASHINFER = os.getenv("OMNIVOICE_FLASHINFER", "1") == "1" and DEVICE.startswith("cuda")
CUDA_GRAPH = os.getenv("OMNIVOICE_CUDA_GRAPH", "0") == "1"
NUM_STEP = int(os.getenv("OMNIVOICE_STEPS", "16"))
VOICES_DIR = Path(os.getenv("OMNIVOICE_VOICES", "/voices"))
DESIGNS = {
    "design:female, american accent": "Designed: female, American",
    "design:female, low pitch, british accent": "Designed: female, low, British",
    "design:male, american accent": "Designed: male, American",
    "design:male, low pitch, british accent": "Designed: male, low, British",
}

_model = None
_ready = False  # model loaded, clones encoded and warmed up
_prompts: dict[str, object] = {}
_lock = threading.Lock()


def _load_clones() -> None:
    from omnivoice import VoiceClonePrompt

    for wav in sorted(VOICES_DIR.glob("*.wav")):
        name, cached = wav.stem, wav.with_suffix(".pt")
        txt = wav.with_suffix(".txt")
        ref_text = txt.read_text().strip() if txt.exists() else None
        if cached.exists() and cached.stat().st_mtime >= max(wav.stat().st_mtime, txt.stat().st_mtime if txt.exists() else 0):
            _prompts[f"clone:{name}"] = VoiceClonePrompt.load(str(cached))
        else:
            prompt = _model.create_voice_clone_prompt(ref_audio=str(wav), ref_text=ref_text)
            prompt.save(str(cached))
            _prompts[f"clone:{name}"] = prompt
        print(f"voice clone:{name} ready (transcript: {'given' if ref_text else 'auto'})", flush=True)


def _load() -> None:
    global _model, _ready
    from omnivoice import OmniVoice

    print(f"Loading {MODEL} (revision={REVISION}, num_step={NUM_STEP}, device={DEVICE})", flush=True)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        os.getenv("OMNIVOICE_DTYPE", "float32" if DEVICE == "cpu" else "float16")]
    kwargs = {"device_map": DEVICE, "dtype": dtype}
    if REVISION:
        kwargs["revision"] = REVISION
    model = OmniVoice.from_pretrained(MODEL, **kwargs)
    if FLASHINFER:
        # FlashInfer packed attention + fused kernels: ~2.1x faster per sentence on GB10
        # (16 steps 405 -> 190 ms), same word accuracy and speaker similarity. The output is
        # not bit-identical to SDPA. CUDA graphs add only ~4% here, so they are opt-in.
        from omnivoice.models.omnivoice_flashinfer import apply_flashinfer

        apply_flashinfer(model, enable_cuda_graph=CUDA_GRAPH)
        print(f"FlashInfer on (CUDA graphs {'on' if CUDA_GRAPH else 'off'})", flush=True)
    with _lock:
        _model = model
        _load_clones()
        _generate("Ready.", "auto", 1.0)  # warm up kernels (FlashInfer compiles here, first run)
        _ready = True
    print(f"OmniVoice ready; voices: {sorted(_prompts) + sorted(DESIGNS) + ['auto']}", flush=True)


def _generate(text: str, voice: str, speed: float, num_step: int | None = None) -> tuple[np.ndarray, float]:
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

    voice, _, step_suffix = voice.partition("@")
    if step_suffix.isdigit():
        num_step = num_step or max(4, min(64, int(step_suffix)))
    kwargs: dict = {"text": text, "speed": speed,
                    "generation_config": OmniVoiceGenerationConfig(num_step=num_step or NUM_STEP)}
    if voice in _prompts:
        kwargs["voice_clone_prompt"] = _prompts[voice]
    elif voice.startswith("design:"):
        kwargs["instruct"] = voice.removeprefix("design:").strip()
    elif voice != "auto":
        raise KeyError(f"unknown voice {voice!r}")
    t0 = time.perf_counter()
    audio = _model.generate(**kwargs)[0]
    return np.asarray(audio, dtype=np.float32).reshape(-1), (time.perf_counter() - t0) * 1000


def _synthesize(text: str, voice: str, speed: float, num_step: int | None) -> tuple[np.ndarray, float]:
    with _lock:
        return _generate(text, voice, speed, num_step)


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load, daemon=True).start()
    yield


app = FastAPI(title="voice-harness OmniVoice TTS", lifespan=lifespan)


@app.get("/health")
async def health():
    if not _ready:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok", "num_step": NUM_STEP}


@app.get("/voices")
async def voices():
    out = []
    for k in sorted(_prompts):
        name = k.removeprefix("clone:")
        out.append({"id": k, "description": f"Cloned: {name} ({NUM_STEP} steps)", "kind": "clone"})
        if NUM_STEP != 32:
            out.append({"id": f"{k}@32", "description": f"Cloned: {name} (32 steps)", "kind": "clone"})
    out += [{"id": k, "description": d, "kind": "design"} for k, d in DESIGNS.items()]
    out.append({"id": "auto", "description": "Auto voice (varies)", "kind": "auto"})
    return {"voices": out}


@app.post("/synthesize")
async def synthesize(request: Request):
    if not _ready:
        return JSONResponse({"error": "model loading"}, status_code=503)
    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "empty text"}, status_code=400)
    voice = str(body.get("voice_id") or "auto")
    speed = float(body.get("speed", 1.0))
    num_step = body.get("num_step")
    num_step = max(4, min(64, int(num_step))) if num_step else None
    try:
        audio, infer_ms = await run_in_threadpool(_synthesize, text, voice, speed, num_step)
    except KeyError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:  # noqa: BLE001 - report any synthesis failure as a 500
        return JSONResponse({"error": f"generation failed: {e}"}, status_code=500)
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    return Response(
        content=pcm16.tobytes(),
        media_type="application/octet-stream",
        headers={"X-Sample-Rate": str(SAMPLE_RATE), "X-Channels": "1", "X-Sample-Width": "2",
                 "X-Infer-Ms": f"{infer_ms:.1f}"},
    )


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("LISTEN_HOST", "0.0.0.0"), port=int(os.getenv("LISTEN_PORT", "4226")))
