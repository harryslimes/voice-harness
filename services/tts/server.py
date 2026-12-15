"""Kokoro TTS server.

POST /synthesize  JSON {"text", "voice_id"="af_heart", "speed"=1.0}
                  -> raw PCM16 24 kHz mono (headers X-Sample-Rate, X-Infer-Ms)
GET  /voices      -> {"voices": [...]}
GET  /health      -> 200 once loaded, 503 while loading

Ported from Muse's nvidia/docker/kokoro_tts_server.py. Changes: synthesis runs
in a worker thread (the old handler blocked the event loop); output is clipped
rather than peak-normalised per request, so sentence-by-sentence chunks keep a
consistent loudness; the model loads in the background so /health reflects it.
"""

import os
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

SAMPLE_RATE = 24000
DEVICE = os.getenv("KOKORO_DEVICE", "").lower() or None  # None = auto (GPU if available)

# voice_id -> (lang_code, description)
VOICES = {
    "af_heart": ("a", "Heart (American, Female)"),
    "af_alloy": ("a", "Alloy (American, Female)"),
    "af_aoede": ("a", "Aoede (American, Female)"),
    "af_bella": ("a", "Bella (American, Female)"),
    "af_jessica": ("a", "Jessica (American, Female)"),
    "af_kore": ("a", "Kore (American, Female)"),
    "af_nicole": ("a", "Nicole (American, Female)"),
    "af_nova": ("a", "Nova (American, Female)"),
    "af_river": ("a", "River (American, Female)"),
    "af_sarah": ("a", "Sarah (American, Female)"),
    "af_sky": ("a", "Sky (American, Female)"),
    "am_adam": ("a", "Adam (American, Male)"),
    "am_echo": ("a", "Echo (American, Male)"),
    "am_eric": ("a", "Eric (American, Male)"),
    "am_liam": ("a", "Liam (American, Male)"),
    "am_michael": ("a", "Michael (American, Male)"),
    "am_onyx": ("a", "Onyx (American, Male)"),
    "bf_emma": ("b", "Emma (British, Female)"),
    "bf_isabella": ("b", "Isabella (British, Female)"),
    "bm_george": ("b", "George (British, Male)"),
    "bm_lewis": ("b", "Lewis (British, Male)"),
    "bm_fable": ("b", "Fable (British, Male)"),
}
DEFAULT_VOICE = "af_heart"

@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load, daemon=True).start()
    yield


app = FastAPI(title="voice-harness Kokoro TTS", lifespan=lifespan)
_pipelines: dict[tuple[str, str | None], object] = {}
_ready = False
_lock = threading.Lock()


def _pipeline(lang: str, device: str | None):
    key = (lang, device)
    if key not in _pipelines:
        from kokoro import KPipeline

        kwargs = {"lang_code": lang}
        if device:
            kwargs["device"] = device
        print(f"Loading Kokoro lang={lang} device={device or 'auto'}", flush=True)
        _pipelines[key] = KPipeline(**kwargs)
    return _pipelines[key]


def _run(text: str, voice: str, speed: float, device: str | None) -> np.ndarray:
    lang = VOICES[voice][0]
    chunks = [
        np.asarray(audio, dtype=np.float32)
        for _g, _p, audio in _pipeline(lang, device)(text, voice=voice, speed=speed)
        if audio is not None
    ]
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def _synthesize(text: str, voice: str, speed: float) -> tuple[np.ndarray, float]:
    with _lock:
        t0 = time.perf_counter()
        try:
            audio = _run(text, voice, speed, DEVICE)
        except Exception as e:
            if DEVICE == "cpu":
                raise
            print(f"GPU synthesis failed ({e}); retrying on CPU", flush=True)
            audio = _run(text, voice, speed, "cpu")
        return audio, (time.perf_counter() - t0) * 1000


def _load() -> None:
    global _ready
    with _lock:
        _run("Ready.", DEFAULT_VOICE, 1.0, DEVICE)  # loads weights + voice, warms up
    _ready = True
    print("Kokoro ready", flush=True)




@app.get("/health")
async def health():
    if not _ready:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok"}


@app.get("/voices")
async def voices():
    return {"voices": [{"id": k, "lang_code": v[0], "description": v[1]} for k, v in VOICES.items()]}


@app.post("/synthesize")
async def synthesize(request: Request):
    if not _ready:
        return JSONResponse({"error": "model loading"}, status_code=503)
    body = await request.json()
    text = str(body.get("text", "")).strip()
    voice = body.get("voice_id", DEFAULT_VOICE)
    voice = voice if voice in VOICES else DEFAULT_VOICE
    speed = float(body.get("speed", 1.0))
    if not text:
        return JSONResponse({"error": "empty text"}, status_code=400)
    try:
        audio, infer_ms = await run_in_threadpool(_synthesize, text, voice, speed)
    except Exception as e:  # noqa: BLE001 - report any synthesis failure as a 500
        return JSONResponse({"error": f"generation failed: {e}"}, status_code=500)
    if audio.size == 0:
        return JSONResponse({"error": "no audio generated"}, status_code=500)
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    return Response(
        content=pcm16.tobytes(),
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(SAMPLE_RATE),
            "X-Channels": "1",
            "X-Sample-Width": "2",
            "X-Infer-Ms": f"{infer_ms:.1f}",
        },
    )


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("LISTEN_HOST", "0.0.0.0"), port=int(os.getenv("LISTEN_PORT", "4225")))
