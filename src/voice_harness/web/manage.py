"""The server's own management page (/manage) and the read-only status it shows.

  GET /manage       the page (web/static/manage.html + manage.js; no build step)
  GET /api/status   engines, speech-to-text models, sessions, normalisation rules

The page only calls existing endpoints to change or try things: /v1/audio/speech
(voice preview), /v1/audio/transcriptions (mic test), /v1/audio/normalize (rules
preview) and PUT /v1/pronunciations. Those, and /api/status, need the bearer key when
VH_SPEECH_API_KEY is set; the page asks for it and keeps it in sessionStorage.

Setup (platform_setup.py):
  GET  /api/setup           this machine, the models that suit it, which are running,
                            the install commands, the saved choices (same key rule)
  POST /api/setup/choices   save default choices to state/setup.json (applied at the
                            next server start). Needs the admin token (state/admin-token,
                            or `voice-harness setup --token`), whoever is asking: behind
                            `tailscale serve` every request looks local. Browser requests
                            from another origin are refused. Nothing here installs,
                            downloads or starts anything; that is the CLI's job.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import hmac
import os
import subprocess
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from voice_harness import platform_setup as ps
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
        if key and not hmac.compare_digest(request.headers.get("authorization", "").encode(),
                                           f"Bearer {key}".encode()):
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

    machine: dict = {}

    async def running(port: int | None) -> bool:
        if port is None:
            return False
        try:
            async with httpx.AsyncClient(timeout=1.5) as c:
                return (await c.get(f"http://127.0.0.1:{port}/health")).status_code == 200
        except httpx.HTTPError:
            return False

    @app.get("/api/setup")
    async def setup_info(request: Request):
        if (r := refused(request)) is not None:
            return r
        if not machine:
            machine.update(await asyncio.to_thread(ps.detect))
        plat = request.query_params.get("platform") or machine["platform"]
        if plat not in ps.PLATFORMS:
            return JSONResponse({"error": {"message": "unknown platform"}}, status_code=400)
        comps = ps.components(plat)
        ups = await asyncio.gather(*(running(c["port"]) for c in comps))
        for c, up in zip(comps, ups, strict=True):
            c["running"] = up if c["kind"] != "turn" else None
        saved = ps.load_choices()
        return {"machine": machine, "platform": plat, "components": comps, "commands": ps.commands(plat),
                "choices": saved, "defaults": ps.default_choices(plat), "env_overrides": ps.overridden(),
                "in_effect": {"stt_default": stt_models.default, "tts_default": default_voice,
                              "smart_turn": "int8" if os.environ.get("VOICE_HARNESS_SMART_TURN", "").lower() == "cpu"
                              else "fp32"}}

    @app.post("/api/setup/choices")
    async def setup_choices(request: Request):
        origin = request.headers.get("origin")
        hosts = {request.headers.get("host", ""), request.headers.get("x-forwarded-host", "")}
        if origin and origin.split("://", 1)[-1] not in hosts:
            return JSONResponse({"error": {"message": "cross-origin request refused"}}, status_code=403)
        if not ps.token_ok(request.headers.get("authorization", "")):
            return JSONResponse({"error": {"message": "admin token needed (state/admin-token on the server, "
                                                      "or run: uv run voice-harness setup --token)"}},
                                status_code=401)
        try:
            body = await request.json()
            saved = ps.save_choices(body if isinstance(body, dict) else {})
        except ValueError as e:
            return JSONResponse({"error": {"message": str(e)}}, status_code=400)
        return {"saved": saved, "restart_needed": True, "env_overrides": ps.overridden()}
