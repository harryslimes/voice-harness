"""Speaker verification over HTTP (core/speaker.py): enrol the owner's voice, test it.

  GET    /v1/capabilities            {"speaker_verification": {"available", "min_enroll_seconds",
                                       "default_threshold", "model"}}
  POST   /v1/speaker/profiles        multipart, field "clip" (repeatable): 16 kHz mono PCM16 WAV
                                     (other WAV rates / stereo and other formats are converted)
                                     -> {"profile_id", "seconds", "quality": good|too_short|noisy,
                                         "message", ...}
  GET    /v1/speaker/profiles/{id}   the same info (no embeddings)
  DELETE /v1/speaker/profiles/{id}   -> {"deleted": true}
  POST   /v1/speaker/verify          multipart: "profile_id", one "clip", optional "threshold"
                                     -> {"match", "score", "threshold"}

The realtime side is session.update ``speaker_filter`` (web/realtime.py). Auth as the
speech API: ``Authorization: Bearer <VH_SPEECH_API_KEY>`` when that is set.
"""

from __future__ import annotations

import asyncio
import hmac
import os

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from loguru import logger

from voice_harness.core import speaker

MAX_UPLOAD = 25 * 1024 * 1024
MAX_CLIPS = 20


def _err(message: str, status: int, code: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error", "code": code}},
                        status_code=status)


def decode_clip(data: bytes) -> np.ndarray:
    """A clip -> 16 kHz mono samples on the int16 scale. WAV directly; anything else PyAV reads."""
    if data[:4] == b"RIFF":
        return speaker.read_wav(data)
    from voice_harness.web.speech_api import decode_to_16k

    try:
        return decode_to_16k(data).astype(np.float32)
    except Exception as e:  # any decoder failure is a bad upload
        raise speaker.BadAudio(f"could not read the audio: {e}") from e


class SpeakerService:
    """The model (loaded in the background at start) and the profile store."""

    def __init__(self, store: speaker.ProfileStore | None = None, enc: speaker.SpeakerEncoder | None = None):
        self.store = store or speaker.ProfileStore()
        self.enc = enc or speaker.encoder()
        self.error: str | None = None if speaker.enabled() else "turned off (VH_SPEAKER_VERIFICATION=0)"

    @property
    def available(self) -> bool:
        return self.error is None

    async def warm(self) -> None:
        if not self.available:
            return
        try:
            await asyncio.to_thread(self.enc.load)
            await asyncio.to_thread(self.enc.embed, np.zeros(16000, np.float32))
        except Exception as e:  # noqa: BLE001 - report as unavailable, keep serving the rest
            self.error = f"speaker model failed to load: {e}"
            logger.warning(self.error)

    def filter_for(self, spec) -> speaker.SpeakerFilter | None:
        """session.update ``speaker_filter`` -> a SpeakerFilter (None = off). ValueError
        (with a code attribute) when it can't be honoured."""
        if spec is None or (isinstance(spec, dict) and spec.get("enabled") is False):
            return None
        if not isinstance(spec, dict):
            raise FilterError("speaker_filter must be an object or null", "invalid_speaker_filter")
        if not self.available:
            raise FilterError(f"speaker verification is unavailable: {self.error}",
                              "speaker_verification_unavailable")
        prof = self.store.get(str(spec.get("profile_id") or ""))
        if prof is None:
            raise FilterError(f"no speaker profile {spec.get('profile_id')!r}", "unknown_speaker_profile")
        th = spec.get("threshold")
        if th is None:
            th = speaker.DEFAULT_THRESHOLD
        elif isinstance(th, bool) or not isinstance(th, int | float) or not -1.0 <= th <= 1.0:
            raise FilterError("threshold must be a number between -1 and 1", "invalid_speaker_filter")
        return speaker.SpeakerFilter(profile_id=prof.profile_id, centroid=prof.centroid,
                                     enabled=True, threshold=float(th), encoder=self.enc)


class FilterError(ValueError):
    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


def add_speaker_api(app: FastAPI, service: SpeakerService | None = None) -> SpeakerService:
    svc = service or SpeakerService()
    app.state.speaker = svc
    key = os.environ.get("VH_SPEECH_API_KEY", "").strip()

    async def _warm():  # load the model now, so the first enrolment or session isn't slow
        app.state.speaker_warm = asyncio.get_running_loop().create_task(svc.warm())

    app.router.add_event_handler("startup", _warm)

    def refused(request: Request) -> JSONResponse | None:
        if key and not hmac.compare_digest(request.headers.get("authorization", "").encode(),
                                           f"Bearer {key}".encode()):
            return JSONResponse({"error": {"message": "invalid API key"}}, status_code=401)
        return None

    def unavailable() -> JSONResponse | None:
        if svc.available:
            return None
        return _err(f"speaker verification is unavailable: {svc.error}", 503, "speaker_verification_unavailable")

    async def clips_from(request: Request, limit: int) -> tuple[list[np.ndarray], dict] | JSONResponse:
        try:
            form = await request.form(max_part_size=MAX_UPLOAD)
        except Exception as e:  # noqa: BLE001 - malformed multipart
            return _err(f"expected multipart form data: {e}", 400)
        uploads = [u for u in form.getlist("clip") if not isinstance(u, str)]
        if not uploads:
            return _err('missing audio: send WAV files in the multipart field "clip"', 400, "missing_clip")
        if len(uploads) > limit:
            return _err(f"at most {limit} clip(s)", 400, "too_many_clips")
        clips = []
        for u in uploads:
            try:
                clips.append(decode_clip(await u.read()))
            except speaker.BadAudio as e:
                return _err(f"{u.filename or 'clip'}: {e}", 400, "bad_audio")
        fields = {k: v for k, v in form.items() if isinstance(v, str)}
        return clips, fields

    @app.get("/v1/capabilities")
    async def capabilities(request: Request):
        if (r := refused(request)) is not None:
            return r
        sv = {"available": svc.available, "min_enroll_seconds": speaker.MIN_ENROLL_SECONDS,
              "default_threshold": speaker.DEFAULT_THRESHOLD, "model": speaker.ECAPA512_LM.filename}
        if svc.error:
            sv["error"] = svc.error
        return {"speaker_verification": sv}

    @app.post("/v1/speaker/profiles")
    async def create_profile(request: Request):
        if (r := refused(request) or unavailable()) is not None:
            return r
        got = await clips_from(request, MAX_CLIPS)
        if isinstance(got, JSONResponse):
            return got
        clips, _ = got
        prof = await asyncio.to_thread(speaker.enroll, clips, svc.enc)
        if prof.seconds <= 0:
            return JSONResponse({"profile_id": None, "seconds": 0.0, "quality": "too_short",
                                 "message": prof.message}, status_code=422)
        svc.store.save(prof)
        logger.info(f"speaker profile {prof.profile_id}: {prof.seconds:.0f} s, {prof.quality}")
        return prof.info()

    @app.get("/v1/speaker/profiles/{profile_id}")
    async def get_profile(profile_id: str, request: Request):
        if (r := refused(request)) is not None:
            return r
        prof = svc.store.get(profile_id)
        if prof is None:
            return _err(f"no speaker profile {profile_id!r}", 404, "unknown_speaker_profile")
        return prof.info()

    @app.delete("/v1/speaker/profiles/{profile_id}")
    async def delete_profile(profile_id: str, request: Request):
        if (r := refused(request)) is not None:
            return r
        if not svc.store.delete(profile_id):
            return _err(f"no speaker profile {profile_id!r}", 404, "unknown_speaker_profile")
        return {"profile_id": profile_id, "deleted": True}

    @app.post("/v1/speaker/verify")
    async def verify(request: Request):
        if (r := refused(request) or unavailable()) is not None:
            return r
        got = await clips_from(request, 1)
        if isinstance(got, JSONResponse):
            return got
        (clip,), fields = got
        prof = svc.store.get(fields.get("profile_id", ""))
        if prof is None:
            return _err(f"no speaker profile {fields.get('profile_id')!r}", 404, "unknown_speaker_profile")
        th = None
        if fields.get("threshold"):
            try:
                th = float(fields["threshold"])
            except ValueError:
                return _err("threshold must be a number", 400)
        v = await asyncio.to_thread(speaker.verify, prof, clip, th, svc.enc)
        return {"match": v.match, "score": round(v.score, 4), "threshold": v.threshold}

    return svc
