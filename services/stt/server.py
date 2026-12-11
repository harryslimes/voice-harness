"""Parakeet TDT STT server (ONNX Runtime via onnx-asr).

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
MODEL_NAME = os.getenv("PARAKEET_ONNX_MODEL", "nemo-parakeet-tdt-0.6b-v2")
QUANTIZATION = os.getenv("PARAKEET_QUANTIZATION") or None

@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load, daemon=True).start()
    yield


app = FastAPI(title="voice-harness Parakeet STT", lifespan=lifespan)
_model = None
_lock = threading.Lock()  # one inference at a time; onnx session is shared


def _load() -> None:
    global _model
    import onnx_asr

    print(f"Loading {MODEL_NAME} (quantization={QUANTIZATION})", flush=True)
    model = onnx_asr.load_model(MODEL_NAME, quantization=QUANTIZATION)
    # Warm up so the first real request is not slow.
    model.recognize(np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)
    _model = model
    print("Model ready", flush=True)




@app.get("/health")
async def health():
    if _model is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok", "model": MODEL_NAME}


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
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("LISTEN_PORT", "4224")))
