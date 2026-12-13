"""OpenAI-compatible speech endpoints: ``POST /v1/audio/speech`` (text to speech) and
``POST /v1/audio/transcriptions`` (speech to text with Parakeet).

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

Transcriptions take OpenAI's multipart form: ``file`` (wav, webm/opus, ogg, mp4/m4a,
mp3, flac: whatever a browser's MediaRecorder or a phone records), ``model`` (ignored),
``response_format`` json (default) | text | verbose_json. ``language`` and ``prompt``
are accepted and ignored (Parakeet detects the language). Long recordings are cut
into pieces of up to ~30 s at the quietest point and transcribed in order.

Auth: if VH_SPEECH_API_KEY is set, requests need ``Authorization: Bearer <key>``.
"""

from __future__ import annotations

import asyncio
import hmac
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

from voice_harness.core.normalize import speakable
from voice_harness.core.stt_models import STTModels, UnknownSTTModel
from voice_harness.core.tts import SAMPLE_RATE, TTSBackend, list_voices, parse_voice

MAX_CHARS = 4096  # OpenAI's limit for one request
MAX_UPLOAD = 25 * 1024 * 1024  # OpenAI's limit for one file
STT_RATE = 16000
PIECE_S = 30.0


def decode_to_16k(data: bytes) -> np.ndarray:
    """Any container/codec PyAV can read -> int16 mono 16 kHz."""
    import av

    out: list[np.ndarray] = []
    with av.open(io.BytesIO(data)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("no audio stream in the file")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=STT_RATE)
        for frame in container.decode(stream):
            for f in resampler.resample(frame):
                out.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            out.append(f.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.int16) if out else np.zeros(0, np.int16)


def split_quiet(pcm: np.ndarray, piece_s: float = PIECE_S) -> list[np.ndarray]:
    """Cut into pieces of at most piece_s, each cut at the quietest 50 ms in its last 5 s."""
    n, step = len(pcm), int(piece_s * STT_RATE)
    pieces, start = [], 0
    win = int(0.05 * STT_RATE)
    while n - start > step:
        lo, hi = start + step - 5 * STT_RATE, start + step
        seg = pcm[lo:hi].astype(np.float32)
        energy = np.convolve(seg * seg, np.ones(win), "valid")
        cut = lo + int(np.argmin(energy)) + win // 2
        pieces.append(pcm[start:cut])
        start = cut
    pieces.append(pcm[start:])
    return pieces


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


def add_speech_api(app: FastAPI, backends: dict[str, TTSBackend], default_voice: str,
                   stt_models: STTModels | None = None) -> None:
    stt_models = stt_models or STTModels.from_env()
    key = os.environ.get("VH_SPEECH_API_KEY", "").strip()
    http = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=3.0))

    def refused(request: Request) -> JSONResponse | None:
        if key and not hmac.compare_digest(request.headers.get("authorization", "").encode(),
                                           f"Bearer {key}".encode()):
            return JSONResponse({"error": {"message": "invalid API key"}}, status_code=401)
        return None

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        if (r := refused(request)) is not None:
            return r
        try:
            form = await request.form(max_part_size=MAX_UPLOAD)
        except Exception as e:  # noqa: BLE001 - malformed multipart
            return JSONResponse({"error": {"message": f"expected multipart form data: {e}"}}, status_code=400)
        upload = form.get("file")
        if upload is None or isinstance(upload, str):
            return JSONResponse({"error": {"message": "missing file"}}, status_code=400)
        try:  # our model ids; OpenAI's own names (whisper-1, gpt-4o-transcribe, ...) mean the default
            stt_url = stt_models.models[stt_models.resolve(form.get("model"))].url
        except UnknownSTTModel as e:
            return JSONResponse({"error": {"message": str(e), "type": "invalid_request_error",
                                           "code": "unknown_transcription_model"}}, status_code=400)
        fmt = str(form.get("response_format") or "json")
        if fmt not in ("json", "text", "verbose_json"):
            return JSONResponse({"error": {"message": "response_format must be json, text or verbose_json"}},
                                status_code=400)
        data = await upload.read()
        if len(data) > MAX_UPLOAD:
            return JSONResponse({"error": {"message": "file over 25 MB"}}, status_code=413)
        t0 = time.perf_counter()
        try:
            pcm = await asyncio.to_thread(decode_to_16k, data)
        except Exception as e:  # noqa: BLE001 - any undecodable upload
            return JSONResponse({"error": {"message": f"could not decode audio: {e}"}}, status_code=400)
        duration = len(pcm) / STT_RATE
        texts, segments, offset = [], [], 0.0
        for i, piece in enumerate(split_quiet(pcm)):
            if len(piece) < STT_RATE // 10:
                offset += len(piece) / STT_RATE
                continue
            try:
                r = await http.post(f"{stt_url.rstrip('/')}/transcribe", content=piece.tobytes())
                r.raise_for_status()
            except httpx.HTTPError as e:
                return JSONResponse({"error": {"message": f"speech-to-text failed: {e}"}}, status_code=502)
            text = str(r.json().get("text") or "").strip()
            end = offset + len(piece) / STT_RATE
            if text:
                texts.append(text)
                segments.append({"id": i, "start": round(offset, 2), "end": round(end, 2), "text": text})
            offset = end
        text = " ".join(texts)
        headers = {"X-Infer-Ms": f"{(time.perf_counter() - t0) * 1000:.0f}"}
        if fmt == "text":
            return Response(text, media_type="text/plain", headers=headers)
        if fmt == "verbose_json":
            return JSONResponse({"task": "transcribe", "language": "english", "duration": round(duration, 2),
                                 "text": text, "segments": segments}, headers=headers)
        return JSONResponse({"text": text}, headers=headers)

    @app.get("/v1/audio/transcription-models")
    async def transcription_models(request: Request):
        if (r := refused(request)) is not None:
            return r
        return {"object": "list", "default": stt_models.default, "data": await stt_models.listing()}

    @app.get("/v1/audio/voices")
    async def speech_voices(request: Request):
        if (r := refused(request)) is not None:
            return r
        voices = await list_voices(backends)
        listed = {v["backend"] for v in voices}
        engines = [{"id": b.name, "name": b.title or b.name, "available": b.name in listed,
                    "default_voice": f"{b.name}|{b.default_voice}",
                    "voices": sum(v["backend"] == b.name for v in voices)}
                   for b in backends.values()]
        want = request.query_params.get("backend")
        if want:
            voices = [v for v in voices if v["backend"] == want]
            engines = [e for e in engines if e["id"] == want]
        return {"voices": voices, "default": default_voice, "backends": engines}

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
        text = speakable(text, backend.text_profile, voice)  # core/normalize.py, per-engine rules
        if not text:
            return JSONResponse({"error": {"message": "nothing speakable in input (only emoji/symbols?)"}},
                                status_code=400)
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
