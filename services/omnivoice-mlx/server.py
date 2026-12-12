"""OmniVoice TTS on Apple Silicon (MLX, via mlx-audio). Same API and voice ids as
services/omnivoice: clone:<name> (and @N steps), design:<description>, auto.

POST /synthesize  {"text", "voice_id", "speed"?, "num_step"?} -> PCM16 24 kHz mono
                  (headers X-Sample-Rate, X-Channels, X-Sample-Width, X-Infer-Ms)
GET  /voices      {"voices": [{"id", "description", "kind"}]}
GET  /health      200 {"status": "ok", "num_step"} once loaded and warmed up

Clones: <name>.wav (+ <name>.txt with its transcript) in OMNIVOICE_VOICES; each is
encoded once at start-up (ref tokens cached in memory), not per request.

Env:
  OMNIVOICE_MLX_MODEL  repo id (default mlx-community/OmniVoice-bf16)
  OMNIVOICE_REVISION   pinned commit (optional)
  OMNIVOICE_STEPS      default steps (16; "@N" on a voice id overrides it)
  OMNIVOICE_VOICES     clone directory (default ~/.voice-harness/omnivoice-voices)
  LISTEN_PORT          4226

M2 Max, bf16, 5.4 s sentence: clone 2.9 s at 16 steps / 1.6 s at 8 (reference re-encoded
each time in that test; cached here); auto 1.6 s / 0.8 s. "speed" is not supported here
(ignored); the harness sends 1.0 for OmniVoice.
"""

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

SAMPLE_RATE = 24000
MODEL_ID = os.getenv("OMNIVOICE_MLX_MODEL", "mlx-community/OmniVoice-bf16")
REVISION = os.getenv("OMNIVOICE_REVISION") or None
NUM_STEP = int(os.getenv("OMNIVOICE_STEPS", "16"))
VOICES_DIR = Path(os.path.expanduser(os.getenv("OMNIVOICE_VOICES", "~/.voice-harness/omnivoice-voices")))
REF_MAX_S = float(os.getenv("OMNIVOICE_REF_MAX_S", "10"))
DESIGNS = {
    "design:female, american accent": "Designed: female, American",
    "design:female, low pitch, british accent": "Designed: female, low, British",
    "design:male, american accent": "Designed: male, American",
    "design:male, low pitch, british accent": "Designed: male, low, British",
}

_model = None
_ready = False
_clones: dict[str, tuple[object, str | None]] = {}  # voice id -> (ref tokens, transcript)
# MLX streams belong to the thread that made them: load and generate on one worker thread.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


def _load() -> None:
    global _model, _ready
    from huggingface_hub import snapshot_download
    from mlx_audio.tts.models.omnivoice.utils import create_voice_clone_prompt
    from mlx_audio.tts.utils import load_model

    print(f"Loading {MODEL_ID} (revision={REVISION}, num_step={NUM_STEP})", flush=True)
    _model = load_model(snapshot_download(MODEL_ID, revision=REVISION))
    for wav in sorted(VOICES_DIR.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        ref_text = txt.read_text().strip() if txt.exists() else None
        tokens = create_voice_clone_prompt(str(wav), tokenizer=_model.audio_tokenizer, max_duration_s=REF_MAX_S)
        _clones[f"clone:{wav.stem}"] = (tokens, ref_text)
        print(f"voice clone:{wav.stem} ready (transcript: {'given' if ref_text else 'none'})", flush=True)
    _generate("Ready.", "auto", None)  # warm up
    _ready = True
    print(f"OmniVoice (MLX) ready; voices: {sorted(_clones) + sorted(DESIGNS) + ['auto']}", flush=True)


def _generate(text: str, voice: str, num_step: int | None) -> tuple[np.ndarray, float]:
    voice, _, suffix = voice.partition("@")
    if suffix.isdigit():
        num_step = num_step or max(4, min(64, int(suffix)))
    kwargs: dict = {"text": text, "num_steps": num_step or NUM_STEP}
    if voice in _clones:
        kwargs["ref_tokens"], kwargs["ref_text"] = _clones[voice]
    elif voice.startswith("design:"):
        kwargs["instruct"] = voice.removeprefix("design:").strip()
    elif voice != "auto":
        raise KeyError(f"unknown voice {voice!r}")
    import mlx.core as mx

    t0 = time.perf_counter()
    try:
        parts = [np.asarray(r.audio, dtype=np.float32).reshape(-1) for r in _model.generate(**kwargs)]
    finally:
        # MLX keeps freed buffers for reuse with no size limit: left alone the cache grew
        # to 24 GB and pushed everything else on the Mac into swap.
        mx.clear_cache()
    audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    return audio, (time.perf_counter() - t0) * 1000


@asynccontextmanager
async def lifespan(_app):
    _worker.submit(_load)
    yield


app = FastAPI(title="voice-harness OmniVoice TTS (MLX)", lifespan=lifespan)


@app.get("/health")
async def health():
    if not _ready:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok", "num_step": NUM_STEP, "runtime": "mlx"}


@app.get("/voices")
async def voices():
    out = []
    for k in sorted(_clones):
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
    num_step = body.get("num_step")
    num_step = max(4, min(64, int(num_step))) if num_step else None
    try:
        audio, infer_ms = await asyncio.get_running_loop().run_in_executor(
            _worker, _generate, text, voice, num_step)
    except KeyError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:  # noqa: BLE001 - report any synthesis failure as a 500
        return JSONResponse({"error": f"generation failed: {e}"}, status_code=500)
    if audio.size == 0:
        return JSONResponse({"error": "no audio generated"}, status_code=500)
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    return Response(
        content=pcm16.tobytes(),
        media_type="application/octet-stream",
        headers={"X-Sample-Rate": str(SAMPLE_RATE), "X-Channels": "1", "X-Sample-Width": "2",
                 "X-Infer-Ms": f"{infer_ms:.1f}"},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("LISTEN_PORT", "4226")))
