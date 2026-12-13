"""The server's own management page (/manage) and the read-only status it shows.

  GET /manage       the page (web/static/manage.html + manage.js; no build step)
  GET /api/status   engines, speech-to-text models, sessions, normalisation rules

The page only calls existing endpoints to change or try things: /v1/audio/speech
(voice preview), /v1/audio/transcriptions (mic test), /v1/audio/normalize (rules
preview) and PUT /v1/pronunciations. Those, and /api/status, need the bearer key when
VH_SPEECH_API_KEY is set; the page asks for it and keeps it in sessionStorage.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import subprocess
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from voice_harness.core import normalize as norm
from voice_harness.core.normalize import default_pronunciations, parse_pronunciations, profile_for
from voice_harness.core.stt_models import STTModels
from voice_harness.core.tts import TTSBackend, list_voices

STATIC = Path(__file__).parent / "static"
ROOT = Path(__file__).resolve().parents[3]


def _version() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h %cs"],
                             check=False, capture_output=True, text=True, timeout=2)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _profile_json(p: norm.Profile) -> dict:
    return {k: v for k, v in dataclasses.asdict(p).items() if v not in (None, {})}


def _changes(p: norm.Profile) -> dict:
    """Where ``p`` differs from DEFAULT."""
    d = norm.DEFAULT
    out = {k: getattr(p, k) for k in ("currency", "units", "ellipsis", "emoji") if getattr(p, k) != getattr(d, k)}
    symbols = {k: v for k, v in p.symbols.items() if d.symbols.get(k) != v}
    return {**out, "symbols": symbols} if symbols else out


def add_manage(app: FastAPI, *, backends: dict[str, TTSBackend], default_voice: str,
               stt_models: STTModels, agent_kind: str, sessions: dict[str, int]) -> None:
    started = time.time()
    version = _version()

    def refused(request: Request) -> JSONResponse | None:
        key = os.environ.get("VH_SPEECH_API_KEY", "").strip()
        if key and request.headers.get("authorization", "") != f"Bearer {key}":
            return JSONResponse({"error": {"message": "invalid API key"}}, status_code=401)
        return None

    @app.get("/manage")
    async def manage_page():
        page = (STATIC / "manage.html").read_text(encoding="utf-8")
        js = STATIC / "manage.js"
        v = hashlib.sha256(js.read_bytes()).hexdigest()[:10]
        page = page.replace('"/static/manage.js"', f'"/static/manage.js?v={v}"')
        return HTMLResponse(page, headers={"Cache-Control": "no-cache"})

    @app.get("/api/status")
    async def status(request: Request):
        if (r := refused(request)) is not None:
            return r
        voices = await list_voices(backends)
        engines = []
        for b in backends.values():
            n = sum(v["backend"] == b.name for v in voices)
            engines.append({"id": b.name, "name": b.title or b.name, "available": n > 0, "voices": n,
                            "default_voice": f"{b.name}|{b.default_voice}", "profile": b.text_profile,
                            "rules": _changes(profile_for(b.text_profile))})
        pron = default_pronunciations()
        try:
            text = pron.path.read_text(encoding="utf-8")
        except OSError:
            text = ""
        return {
            "version": version,
            "uptime_s": round(time.time() - started),
            "agent": agent_kind,
            "auth": bool(os.environ.get("VH_SPEECH_API_KEY", "").strip()),
            "sessions": {"active": sum(sessions.values()), **sessions},
            "default_voice": default_voice,
            "tts": engines,
            "stt": {"default": stt_models.default, "models": await stt_models.listing()},
            "normalize": {
                "default": _profile_json(norm.DEFAULT),
                "overrides": {k: _profile_json(p) for k, p in norm.PROFILES.items()},
                "pronunciations": {"path": str(pron.path), "entries": len(parse_pronunciations(text)[0]),
                                   "builtin": len(pron.defaults)},
            },
        }
