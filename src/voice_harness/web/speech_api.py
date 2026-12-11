"""OpenAI-compatible text-to-speech: ``POST /v1/audio/speech``.

Lets other tools speak with this harness's voices (the cloned ones included):
Hermes Talk's cascade mode (``TALK_CASCADE_TTS=openai``,
``TALK_CASCADE_OPENAI_BASE_URL=https://<host>:8770/v1``), Hermes's own
OpenAI-compatible TTS provider, open-cascade's ``TTS_PROVIDER=openai-compatible``.

Request (OpenAI's shape):
    {"input": "text", "voice": "breeze16|clone:samantha_02", "model": "<ignored>",
     "response_format": "pcm" | "wav", "speed": 1.0}
``voice`` is any id from ``GET /v1/audio/voices`` (the same ids as the page's
Voice dropdown); a bare backend name (``omnivoice``) uses its default voice,
and an unknown or empty voice uses the server default. ``pcm`` is 16-bit mono
24 kHz, streamed as it is generated for the streaming backends (Breeze,
VoxCPM); ``wav`` is the same audio in a WAV container, sent once complete.

Auth: if VH_SPEECH_API_KEY is set, requests need ``Authorization: Bearer <key>``.
"""

from __future__ import annotations

import io
import os
import time
import wave
from collections.abc import AsyncIterator

import httpx
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pipecat.utils.text.transforms.strip_markdown import strip_markdown

from voice_harness.core.tts import SAMPLE_RATE, TTSBackend, list_voices, parse_voice

MAX_CHARS = 4096  # OpenAI's limit for one request


def _to_24k(pcm: bytes, rate: int) -> bytes:
    """VoxCPM2 streams 48 kHz: halve it. Other rates are passed through unchanged
    only when they already are 24 kHz (checked by the caller)."""
    if rate == SAMPLE_RATE:
        return pcm
    x = np.frombuffer(pcm, dtype="<i2").astype(np.int32)
    x = x[: len(x) // 2 * 2].reshape(-1, 2).mean(axis=1)
    return x.astype("<i2").tobytes()


def _wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def add_speech_api(app: FastAPI, backends: dict[str, TTSBackend], default_voice: str) -> None:
    key = os.environ.get("VH_SPEECH_API_KEY", "").strip()
    http = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=3.0))

    def refused(request: Request) -> JSONResponse | None:
        if key and request.headers.get("authorization", "") != f"Bearer {key}":
            return JSONResponse({"error": {"message": "invalid API key"}}, status_code=401)
        return None

    @app.get("/v1/audio/voices")
    async def speech_voices(request: Request):
        if (r := refused(request)) is not None:
            return r
        return {"voices": await list_voices(backends), "default": default_voice}

    @app.post("/v1/audio/speech")
    async def speech(request: Request):
        if (r := refused(request)) is not None:
            return r
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": {"message": "body must be JSON"}}, status_code=400)
        text = (await strip_markdown(str(body.get("input") or ""), "sentence")).strip()
        if not text:
            return JSONResponse({"error": {"message": "input is empty"}}, status_code=400)
        if len(text) > MAX_CHARS:
            return JSONResponse({"error": {"message": f"input over {MAX_CHARS} characters"}}, status_code=400)
        fmt = str(body.get("response_format") or "pcm").lower()
        if fmt not in ("pcm", "wav"):
            return JSONResponse({"error": {"message": "response_format must be pcm or wav"}}, status_code=400)
        name, voice = parse_voice(str(body.get("voice") or ""), backends, default_voice)
        backend = backends[name]
        speed = float(body.get("speed") or backend.speed or 1.0)
        headers = {"X-Voice": f"{name}|{voice}", "X-Sample-Rate": str(SAMPLE_RATE)}
        t0 = time.perf_counter()

        if backend.kind == "voxcpm":  # streaming backends: Breeze, VoxCPM2, VoxCPM 1.5
            req = http.build_request("POST", f"{backend.url.rstrip('/')}/tts_stream",
                                     json={"text": text, "voice_id": voice, "prefill_chunks": 1})
            try:
                upstream = await http.send(req, stream=True)
                upstream.raise_for_status()
            except httpx.HTTPError as e:
                return JSONResponse({"error": {"message": f"TTS backend {name} failed: {e}"}}, status_code=502)
            rate = int(upstream.headers.get("X-Sample-Rate", SAMPLE_RATE))
            if rate not in (SAMPLE_RATE, 2 * SAMPLE_RATE):
                await upstream.aclose()
                return JSONResponse({"error": {"message": f"{name} produces {rate} Hz audio"}}, status_code=502)

            async def chunks() -> AsyncIterator[bytes]:
                step = 4 if rate != SAMPLE_RATE else 2  # whole frames before resampling
                left = b""
                try:
                    async for data in upstream.aiter_bytes():
                        data = left + data
                        cut = len(data) - len(data) % step
                        left = data[cut:]
                        if cut:
                            yield _to_24k(data[:cut], rate)
                finally:
                    await upstream.aclose()

            if fmt == "pcm":
                return StreamingResponse(chunks(), media_type="audio/pcm", headers=headers)
            pcm = b"".join([c async for c in chunks()])
            return Response(_wav(pcm), media_type="audio/wav", headers=headers)

        try:  # Kokoro / OmniVoice: one request, whole sentence back
            r = await http.post(f"{backend.url.rstrip('/')}/synthesize",
                                json={"text": text, "voice_id": voice, "speed": speed})
            r.raise_for_status()
        except httpx.HTTPError as e:
            return JSONResponse({"error": {"message": f"TTS backend {name} failed: {e}"}}, status_code=502)
        headers["X-Infer-Ms"] = f"{(time.perf_counter() - t0) * 1000:.0f}"
        if fmt == "wav":
            return Response(_wav(r.content), media_type="audio/wav", headers=headers)
        return Response(r.content, media_type="audio/pcm", headers=headers)
