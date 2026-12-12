"""Cohere Transcribe 2 STT on Apple Silicon (MLX, via mlx-audio). Same API as services/stt.

POST /transcribe  body: raw PCM16 16 kHz mono, or a WAV file
                  -> {"text", "duration_seconds", "infer_ms"}
GET  /health      -> 200 {"status": "ok", "model"} once loaded, 503 while loading

Env:
  MLX_STT_MODEL     repo id (default mlx-community/cohere-transcribe-2.0-bf16;
                    nativ-community/cohere-transcribe-2.0-4bit for the 4-bit build)
  MLX_STT_REVISION  pinned commit (optional)
  COHERE_LANGUAGE   en (default)
  COHERE_MODE       verbatim (default) | clean
  LISTEN_PORT       4231

M2 Max, warm: a 4.7 s turn in ~150 ms, 31 s in ~0.8 s (bf16, 4.2 GiB peak); 4-bit 1.65 GiB.
Run: uv run --no-project --python 3.12 --with "mlx-audio==0.6.10" --with fastapi
     --with "uvicorn[standard]" python services/stt-mlx/server.py   (scripts/mac.sh does this)
"""

import io
import os
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

SAMPLE_RATE = 16000
MODEL_ID = os.getenv("MLX_STT_MODEL", "mlx-community/cohere-transcribe-2.0-bf16")
REVISION = os.getenv("MLX_STT_REVISION") or None
LANGUAGE = os.getenv("COHERE_LANGUAGE", "en") or "auto"
MODE = os.getenv("COHERE_MODE", "verbatim")

_model = None
# MLX streams belong to the thread that made them: load and run on one worker thread.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


@asynccontextmanager
async def lifespan(_app):
    _worker.submit(_load)
    yield


app = FastAPI(title="voice-harness STT (Cohere Transcribe 2, MLX)", lifespan=lifespan)


def _load() -> None:
    global _model
    from huggingface_hub import snapshot_download
    from mlx_audio.stt.utils import load_model

    print(f"Loading {MODEL_ID} (revision={REVISION})", flush=True)
    model = load_model(snapshot_download(MODEL_ID, revision=REVISION))
    for seconds in (1, 3):  # warm up
        _run(model, np.zeros(SAMPLE_RATE * seconds, dtype=np.float32))
    _model = model
    print("Model ready", flush=True)


def _run(model, audio: np.ndarray) -> str:
    import mlx.core as mx

    try:
        out = model.generate(audio, language=LANGUAGE, transcript_mode=MODE, sample_rate=SAMPLE_RATE)
        return (out.text or "").strip()
    finally:
        # MLX keeps freed buffers for reuse with no size limit: left alone the cache grew
        # to 14 GB, pushing the weights into swap (a 2-6 s first call after idle).
        mx.clear_cache()


@app.get("/health")
async def health():
    if _model is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok", "model": MODEL_ID}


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
    t0 = time.perf_counter()
    text = _run(_model, audio)
    return text, (time.perf_counter() - t0) * 1000


@app.post("/transcribe")
async def transcribe(request: Request):
    import asyncio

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
    if len(audio) < SAMPLE_RATE // 10:  # < 100 ms: nothing to say
        return {"text": "", "duration_seconds": duration, "infer_ms": 0.0}
    text, infer_ms = await asyncio.get_running_loop().run_in_executor(_worker, _recognize, audio)
    return {"text": text, "duration_seconds": duration, "infer_ms": round(infer_ms, 1)}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("LISTEN_PORT", "4231")))
