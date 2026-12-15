"""Cohere Transcribe 2 STT server (GPU, transformers). Same API as services/stt.

POST /transcribe  body: raw PCM16 16 kHz mono, or a WAV file
                  -> {"text", "duration_seconds", "infer_ms"}
GET  /health      -> 200 {"status": "ok", "model"} once loaded, 503 while loading

Env:
  COHERE_MODEL      repo id (default CohereLabs/cohere-transcribe-2.0)
  COHERE_REVISION   pinned commit (default: the one evaluated)
  COHERE_PRECISION  bf16 (default) | fp8 (encoder GEMMs from the shipped fp8_scales)
  COHERE_LANGUAGE   en (default; pass the language for short turns, per the model card)
  COHERE_MODE       verbatim (default) | clean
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
MODEL_ID = os.getenv("COHERE_MODEL", "CohereLabs/cohere-transcribe-2.0")
REVISION = os.getenv("COHERE_REVISION", "e317dfd3fbb332e2478a9d8f6672a5a73731ce6b")
PRECISION = os.getenv("COHERE_PRECISION", "bf16").lower()
LANGUAGE = os.getenv("COHERE_LANGUAGE", "en") or None
MODE = os.getenv("COHERE_MODE", "verbatim")
if PRECISION not in ("bf16", "fp8"):
    raise SystemExit("COHERE_PRECISION must be bf16 or fp8")

_model = None
_proc = None
_info: dict = {}
_lock = threading.Lock()  # one transcription at a time on the GPU


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load, daemon=True).start()
    yield


app = FastAPI(title="voice-harness STT (Cohere Transcribe 2)", lifespan=lifespan)


def _load() -> None:
    global _model, _proc
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    path = snapshot_download(MODEL_ID, revision=REVISION, ignore_patterns=["tests/*", "assets/*"])
    print(f"Loading {MODEL_ID}@{REVISION[:8]} ({PRECISION})", flush=True)
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
    if PRECISION == "fp8":
        from fp8 import quantize_encoder_fp8

        _info.update(quantize_encoder_fp8(model, hf_hub_download(MODEL_ID, "fp8_scales.safetensors",
                                                                   revision=REVISION)))
        print(f"FP8 encoder: {_info}", flush=True)
    _proc, _model = proc, model
    for seconds in (1, 3):  # warm up (kernels, allocator)
        _run(np.zeros(SAMPLE_RATE * seconds, dtype=np.float32))
    print("Model ready", flush=True)


def _run(audio: np.ndarray) -> str:
    import torch

    inputs = _proc.apply_transcription_request(audio, language=LANGUAGE, transcript_mode=MODE)
    inputs = inputs.to(_model.device, dtype=_model.dtype)
    with torch.inference_mode():
        out = _model.generate(**inputs)
    return _proc.decode(out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0].strip()


@app.get("/health")
async def health():
    if _model is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok", "model": f"cohere-transcribe-2.0 ({PRECISION})", **_info}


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
        text = _run(audio)
        return text, (time.perf_counter() - t0) * 1000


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
    if len(audio) < SAMPLE_RATE // 10:  # < 100 ms: nothing to say
        return {"text": "", "duration_seconds": duration, "infer_ms": 0.0}
    text, infer_ms = await run_in_threadpool(_recognize, audio)
    return {"text": text, "duration_seconds": duration, "infer_ms": round(infer_ms, 1)}


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("LISTEN_HOST", "0.0.0.0"), port=int(os.getenv("LISTEN_PORT", "4230")))
