"""Parakeet TDT on the Apple Neural Engine (Core ML, FluidAudio). Same API as services/stt.

POST /transcribe  body: raw PCM16 16 kHz mono, or a WAV file
                  -> {"text", "duration_seconds", "infer_ms"}
GET  /health      -> 200 {"status": "ok", "model"} once warmed up, 503 before

Runs FluidAudio's CLI (https://github.com/FluidInference/FluidAudio) once per request
and reads its --output-json. Keeps the GPU free for TTS. The first run compiles the
Core ML model (~30 s, cached afterwards); after that a 4.7 s turn takes ~0.37 s
wall-clock on an M2 Max, of which ~0.13 s is the model and the rest process start.

Env:
  FLUIDAUDIO_CLI      path to fluidaudiocli (default ~/.local/bin/fluidaudiocli)
  FLUIDAUDIO_MODEL    v2 (default) | v3 | tdt-ctc-110m
  FLUIDAUDIO_JOBS     concurrent transcriptions (default 2)
  LISTEN_PORT         4233
"""

import asyncio
import io
import json
import os
import tempfile
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

SAMPLE_RATE = 16000
CLI = os.path.expanduser(os.getenv("FLUIDAUDIO_CLI", "~/.local/bin/fluidaudiocli"))
VERSION = os.getenv("FLUIDAUDIO_MODEL", "v2")
_jobs = asyncio.Semaphore(int(os.getenv("FLUIDAUDIO_JOBS", "2")))
_ready = False


class FluidError(RuntimeError):
    pass


async def _cli(pcm: bytes) -> dict:
    with tempfile.TemporaryDirectory(prefix="fluid-") as d:
        wav, out = Path(d) / "in.wav", Path(d) / "out.json"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm)
        proc = await asyncio.create_subprocess_exec(
            CLI, "transcribe", str(wav), "--model-version", VERSION, "--output-json", str(out),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0 or not out.exists():
            raise FluidError(f"fluidaudiocli exit {proc.returncode}: {(stderr or stdout).decode(errors='replace')[-300:]}")
        return json.loads(out.read_text())


async def _warm() -> None:
    global _ready
    if not os.path.isfile(CLI):
        print(f"fluidaudiocli not found at {CLI} (FLUIDAUDIO_CLI)", flush=True)
        return
    print(f"Warming up FluidAudio Parakeet {VERSION} (first run compiles the Core ML model)", flush=True)
    try:
        await _cli(b"\0\0" * SAMPLE_RATE)
    except FluidError as e:
        print(f"warm-up failed: {e}", flush=True)
        return
    _ready = True
    print("Model ready", flush=True)


@asynccontextmanager
async def lifespan(_app):
    task = asyncio.create_task(_warm())
    yield
    task.cancel()


app = FastAPI(title="voice-harness STT (Parakeet, Core ML / FluidAudio)", lifespan=lifespan)


@app.get("/health")
async def health():
    if not _ready:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok", "model": f"parakeet-tdt-0.6b-{VERSION} (Core ML)"}


def _pcm(data: bytes) -> bytes:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        with wave.open(io.BytesIO(data), "rb") as wf:
            if wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1:
                raise ValueError("WAV must be mono PCM16 at 16 kHz")
            return wf.readframes(wf.getnframes())
    return data[: len(data) // 2 * 2]


@app.post("/transcribe")
async def transcribe(request: Request):
    if not _ready:
        return JSONResponse({"error": "model loading"}, status_code=503)
    body = await request.body()
    if not body:
        return JSONResponse({"error": "empty audio"}, status_code=400)
    try:
        pcm = _pcm(body)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    duration = len(pcm) / 2 / SAMPLE_RATE
    if duration < 0.1:  # nothing to say
        return {"text": "", "duration_seconds": duration, "infer_ms": 0.0}
    t0 = time.perf_counter()
    async with _jobs:
        try:
            result = await _cli(pcm)
        except FluidError as e:
            return JSONResponse({"error": str(e)}, status_code=500)
    return {"text": str(result.get("text") or "").strip(), "duration_seconds": duration,
            "infer_ms": round((time.perf_counter() - t0) * 1000, 1)}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("LISTEN_PORT", "4233")))
