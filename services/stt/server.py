"""Speech-to-text server: Parakeet-TDT-family models on ONNX Runtime via onnx-asr.

STT_MODEL picks the model (default below; anything else is refused at start):
  parakeet-tdt-0.6b-v2   NVIDIA Parakeet TDT 0.6B v2, English (onnx-asr hub export)
  parakeet-tdt-0.6b-v3   the same, v3, 25 European languages (onnx-asr hub export)
  transcribepsy2-0.6b    QVAC TranscribePsy2-0.6B, a fine-tune of v3 (verbatim mode),
                         exported locally by scripts/export_transcribepsy2.sh into
                         STT_MODEL_DIR (mounted from models/stt/ by compose)
PARAKEET_ONNX_MODEL (an onnx-asr model name) still works and overrides STT_MODEL.

POST /transcribe  body: raw PCM16 16 kHz mono, or a WAV file
                  -> {"text", "duration_seconds", "infer_ms"}
GET  /health      -> 200 {"status": "ok", "model"} once loaded, 503 while loading

Ported from Muse's nvidia/docker/parakeet_stt_server.py. Changes: inference
runs in a worker thread (the old handler blocked the event loop), audio is
passed as an array (no temp file), WAV sample rate is checked, and the
response carries inference time for the trace.
"""

import io
import os
import threading
import time
import wave
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

SAMPLE_RATE = 16000
MODEL_DIR = os.getenv("STT_MODEL_DIR", "/models")
# STT_MODEL -> (onnx-asr model type or hub name, local directory or None for the hub)
PRESETS = {
    "parakeet-tdt-0.6b-v2": ("nemo-parakeet-tdt-0.6b-v2", None),
    "parakeet-tdt-0.6b-v3": ("nemo-parakeet-tdt-0.6b-v3", None),
    "transcribepsy2-0.6b": ("nemo-conformer-tdt", "transcribepsy2-0.6b"),
}
DEFAULT_MODEL = "parakeet-tdt-0.6b-v2"


def resolve_model(env=os.environ) -> tuple[str, str, str | None]:
    """(label, onnx-asr model, local path or None) from STT_MODEL / PARAKEET_ONNX_MODEL."""
    legacy = env.get("PARAKEET_ONNX_MODEL", "").strip()
    if legacy:
        return legacy, legacy, None
    label = env.get("STT_MODEL", "").strip() or DEFAULT_MODEL
    if label not in PRESETS:
        raise SystemExit(f"unknown STT_MODEL {label!r}; choose one of {', '.join(PRESETS)}")
    model, sub = PRESETS[label]
    return label, model, (os.path.join(env.get("STT_MODEL_DIR", MODEL_DIR), sub) if sub else None)


MODEL_LABEL, MODEL_NAME, MODEL_PATH = resolve_model()
QUANTIZATION = os.getenv("PARAKEET_QUANTIZATION") or None

@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load, daemon=True).start()
    yield


app = FastAPI(title="voice-harness STT", lifespan=lifespan)
_model = None
_lock = threading.Lock()  # one inference at a time; onnx session is shared


def _load() -> None:
    global _model
    import onnx_asr

    print(f"Loading {MODEL_LABEL}: {MODEL_NAME} {MODEL_PATH or '(hub)'} (quantization={QUANTIZATION})", flush=True)
    model = onnx_asr.load_model(MODEL_NAME, MODEL_PATH, quantization=QUANTIZATION)
    # Warm up so the first real request is not slow.
    model.recognize(np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)
    _model = model
    print("Model ready", flush=True)




@app.get("/health")
async def health():
    if _model is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok", "model": MODEL_LABEL}


def _decode(data: bytes) -> np.ndarray:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        with wave.open(io.BytesIO(data), "rb") as wf:
            if wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
                raise ValueError("WAV must be PCM16 at 16 kHz")
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            if wf.getnchannels() > 1:
                pcm = pcm.reshape(-1, wf.getnchannels())[:, 0]
    else:
        pcm = np.frombuffer(data[: len(data) // 2 * 2], dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def _recognize(audio: np.ndarray) -> tuple[str, float]:
    with _lock:
        t0 = time.perf_counter()
        text = _model.recognize(audio, sample_rate=SAMPLE_RATE)
        return str(text).strip(), (time.perf_counter() - t0) * 1000


@app.post("/transcribe")
async def transcribe(request: Request):
    if _model is None:
        return JSONResponse({"error": "model loading"}, status_code=503)
    body = await request.body()
    if not body:
        return JSONResponse({"error": "empty audio"}, status_code=400)
    try:
        audio = _decode(body)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    duration = len(audio) / SAMPLE_RATE
    if len(audio) < SAMPLE_RATE // 100:  # < 10 ms
        return {"text": "", "duration_seconds": duration, "infer_ms": 0.0}
    text, infer_ms = await run_in_threadpool(_recognize, audio)
    return {"text": text, "duration_seconds": duration, "infer_ms": round(infer_ms, 1)}


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("LISTEN_HOST", "0.0.0.0"), port=int(os.getenv("LISTEN_PORT", "4224")))
