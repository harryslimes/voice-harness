"""Web server: serves the browser client and runs one pipeline per WebSocket.

    uv run voice-harness serve --agent openai         # needs VH_AGENT_* env
    uv run voice-harness serve --agent fake           # scripted echo agent

Browsers only allow the microphone on https:// or http://localhost. From
another machine on the tailnet either forward the port over SSH
(ssh -L 8770:localhost:8770 <server>, then open http://localhost:8770) or serve
over HTTPS (--ssl-certfile/--ssl-keyfile, e.g. from `tailscale cert`).

Each session writes a trace to traces/session-<time>.jsonl; watch it with
    uv run python -m voice_harness.debug.live traces/session-....jsonl --tail
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hmac
import json
import os
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.frames.frames import OutputTransportMessageUrgentFrame
from pipecat.pipeline.task import PipelineParams
from pipecat.pipeline.worker import PipelineWorker
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.workers.runner import WorkerRunner

from voice_harness.bridges.base import AgentBridge
from voice_harness.bridges.fake import FakeAgent
from voice_harness.core.pipeline import VoiceConfig, build_pipeline, default_components
from voice_harness.core.state import TurnStateTracker
from voice_harness.core.stt_models import SwitchableSTT, UnknownSTTModel
from voice_harness.core.turn import SETTING_KEYS, describe, turn_settings
from voice_harness.debug.trace import Trace
from voice_harness.web.serializer import HarnessSerializer

STATIC = Path(__file__).parent / "web" / "static"
SAMPLES = Path(os.environ.get("VH_SAMPLES_DIR", "samples"))
TRACE_DIR = Path(os.environ.get("VH_TRACE_DIR", "traces"))
# Realtime sessions: live partial transcripts every this many ms of speech (0 = off).
REALTIME_PARTIAL_MS = int(os.environ.get("VH_REALTIME_PARTIAL_MS", "500"))
# Sessions running now, by kind ("live" page, "realtime"): GET /api/sessions, used by
# scripts/deploy.sh to restart the live server only when nobody is talking to it.
ACTIVE_SESSIONS: dict[str, int] = {"live": 0, "realtime": 0}

# Trace events forwarded to the browser (the rest stay in the file).
CLIENT_EVENTS = {
    "state", "stt_interim", "stt_final", "reply_end", "continuation", "barge_in",
    "interruption_confirmed", "interruption_discarded", "agent_error", "bridge_send",
    "bridge_interrupted", "agent_model", "tts_voice", "session_start",
}
MODELS_TTL_S = 60.0


AGENT_KINDS = ("openai", "audition", "fake", "external")


def make_agent(kind: str, model: str | None = None, cfg: VoiceConfig | None = None) -> AgentBridge:
    if kind == "external":
        from voice_harness.bridges.external import ExternalAgent

        return ExternalAgent()
    if kind == "audition":
        from voice_harness.bridges.audition import AuditionAgent
        from voice_harness.core.tts import list_voices

        backends = (cfg or VoiceConfig()).tts_backends
        return AuditionAgent(model=model or None, voices=lambda: list_voices(backends),
                             current_voice=(cfg or VoiceConfig()).tts_default)
    if kind == "openai":
        from voice_harness.bridges.openai_compat import OpenAICompatAgent

        return OpenAICompatAgent(model=model or None)
    if kind == "fake":
        return FakeAgent(
            reply=lambda t: f"You said: {t}. This is the scripted test agent talking back to you.",
        )
    raise ValueError(f"unknown agent {kind!r}")


def create_app(agent_kind: str, cfg: VoiceConfig | None = None) -> FastAPI:
    if cfg is None:
        from voice_harness import platform_setup

        platform_setup.apply_at_start()  # state/setup.json choices, where the environment doesn't say
    cfg = cfg or VoiceConfig()
    app = FastAPI(title="voice-harness")
    from voice_harness.web.pronunciations import add_pronunciation_api
    from voice_harness.web.speech_api import add_speech_api

    add_speech_api(app, cfg.tts_backends, cfg.tts_default, cfg.stt_models)
    add_pronunciation_api(app, cfg.tts_backends, cfg.tts_default)
    from voice_harness.web.speaker_api import add_speaker_api

    speaker_svc = add_speaker_api(app)
    from voice_harness.web.manage import add_manage

    add_manage(app, backends=cfg.tts_backends, default_voice=cfg.tts_default, stt_models=cfg.stt_models,
               agent_kind=agent_kind, sessions=ACTIVE_SESSIONS)

    @app.middleware("http")
    async def revalidate_pages(request, call_next):
        """Browsers must check for a newer page and script on every load (they keep the
        copy if unchanged), so a deployed change can't be hidden by a cached client.js."""
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static"):
            response.headers["Cache-Control"] = "no-cache"
        return response
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    async def index():
        """index.html with each static file's URL versioned by its content, so a phone
        that cached an older client.js must fetch the new one."""
        import hashlib

        from fastapi.responses import HTMLResponse

        page = (STATIC / "index.html").read_text()
        for name in ("client.js", "capture-worklet.js"):
            path = STATIC / name
            if path.exists():
                v = hashlib.sha256(path.read_bytes()).hexdigest()[:10]
                page = page.replace(f'"/static/{name}"', f'"/static/{name}?v={v}"')
        return HTMLResponse(page, headers={"Cache-Control": "no-cache"})

    models_cache: dict = {"at": 0.0, "models": []}

    @app.get("/api/models")
    async def models():
        """Chat models the agent endpoint offers (empty for the fake agent)."""
        if agent_kind != "openai":
            return {"models": [], "default": None}
        from voice_harness.bridges.openai_compat import list_chat_models

        default = os.environ.get("VH_AGENT_MODEL") or None
        if time.monotonic() - models_cache["at"] > MODELS_TTL_S:
            try:
                models_cache["models"] = await list_chat_models()
                models_cache["at"] = time.monotonic()
            except Exception as e:  # noqa: BLE001 - report, keep the default usable
                logger.warning(f"listing models failed: {e}")
                return {"models": [default] if default else [], "default": default, "error": str(e)}
        found = models_cache["models"]
        if default and default not in found:
            found = [default, *found]
        return {"models": found, "default": default}

    @app.get("/samples")
    async def samples_page():
        """Side-by-side listening page for scripts/voice_samples.py output."""
        import html
        import json

        from fastapi.responses import HTMLResponse

        idx_path = SAMPLES / "index.json"
        if not idx_path.exists():
            return HTMLResponse(
                '<p><a href="/">Live</a></p><p>No samples yet: run scripts/http_samples.py</p>'
            )
        idx = json.loads(idx_path.read_text())
        texts = idx["texts"]
        head = "".join(f"<th>{html.escape(t)}</th>" for t in texts)
        groups: dict[str, list[str]] = {}
        for c in idx["configs"]:
            files = {f.name: f for f in (SAMPLES / c["key"]).glob("*.wav")}
            cells = "".join(
                f'<td><audio controls preload="none" src="/samples/files/{c["key"]}/{i}.wav"></audio></td>'
                if f"{i}.wav" in files else "<td></td>"
                for i in range(len(texts))
            )
            ms = f'{c["ms"]} ms per sentence' if c.get("ms") else ""
            groups.setdefault(c.get("model", "Other"), []).append(
                f"<tr><th>{html.escape(c['label'])}<small>{ms}</small></th>{cells}</tr>"
            )
        recordings = []
        for wav in sorted(TRACE_DIR.glob("session-*.wav"), reverse=True)[:12]:
            voice = ""
            jl = wav.with_suffix(".jsonl")
            if jl.exists():
                with jl.open() as fh:
                    first = json.loads(fh.readline() or "{}")
                voice = first.get("voice") or ""
            when = wav.stem.removeprefix("session-")
            when = f"{when[9:11]}:{when[11:13]}:{when[13:15]}, {when[6:8]}/{when[4:6]}"
            recordings.append(
                f"<tr><th>{html.escape(voice)}<small>session {when}</small></th>"
                f'<td><audio controls preload="none" src="/recordings/{wav.name}"></audio></td></tr>'
            )
        live = (
            "<details open><summary>Live session recordings <span>exactly what the server sent "
            f"your browser, newest first</span></summary><div class=wrap><table><tbody>"
            f"{''.join(recordings)}</tbody></table></div></details>"
            if recordings else ""
        )
        from voice_harness.bridges.audition import model_name
        from voice_harness.bridges.feedback import FeedbackStore

        summ = sorted(FeedbackStore().summary().values(),
                      key=lambda v: (-(v.elo or 0), -(v.mean or 0), v.voice))
        fb_rows = "".join(
            f"<tr><th>{html.escape(v.voice.split('|', 1)[-1])}<small>{html.escape(model_name(v.voice))}</small></th>"
            f"<td>{f'{v.mean:.1f} / 5 ({v.ratings})' if v.ratings else ''}</td>"
            f"<td>{f'{v.ab_wins}–{v.ab_losses}' if v.ab_wins or v.ab_losses else ''}</td>"
            f"<td>{v.elo if v.elo is not None else ''}</td>"
            f"<td class=notes>{html.escape('; '.join(v.notes))}</td></tr>"
            for v in summ
        )
        feedback = (
            "<details open><summary>Voice audition feedback <span>from Voice audition mode on the "
            "Live page, best first</span></summary><div class=wrap><table><thead><tr><th>Voice</th>"
            "<th>Rating</th><th>A/B won–lost</th><th>Elo</th><th>Latest notes</th></tr></thead>"
            f"<tbody>{fb_rows}</tbody></table></div></details>" if fb_rows else ""
        )
        para_idx = SAMPLES / "paragraph" / "index.json"
        paragraph = ""
        if para_idx.exists():
            pi = json.loads(para_idx.read_text())
            prow = "".join(
                f"<tr><th>{html.escape(r['label'])}<small>{html.escape(r.get('note', ''))}</small></th>"
                f'<td><audio controls preload="none" src="/samples/files/paragraph/{r["key"]}.wav"></audio></td></tr>'
                for r in pi["rows"]
            )
            paragraph = (
                f"<details open><summary>{html.escape(pi.get('title', 'Long paragraph'))} "
                f"<span>{html.escape(pi.get('subtitle', ''))}</span></summary>"
                f"<p class=para>{html.escape(pi.get('text', ''))}</p>"
                f"<div class=wrap><table><tbody>{prow}</tbody></table></div></details>"
            )
        sections = feedback + paragraph + live + "".join(
            f"<details open><summary>{html.escape(model)} <span>{len(rows)}</span></summary>"
            f'<div class=wrap><table><thead><tr><th></th>{head}</tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table></div></details>"
            for model, rows in groups.items()
        )
        return HTMLResponse(f"""<!doctype html><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1"><title>Voice samples</title>
<style>body{{font:14px system-ui,sans-serif;margin:0;padding:16px;background:#f6f6f4;color:#1d1d1b}}
@media(prefers-color-scheme:dark){{body{{background:#141414;color:#ecece8}}}}
.wrap{{overflow-x:auto}}table{{border-collapse:collapse}}th,td{{padding:8px;border-bottom:1px solid #8884;
text-align:left;vertical-align:middle}}thead th{{font-weight:500;font-size:12px;max-width:260px}}
tbody th{{white-space:nowrap}}p.para{{max-width:720px;opacity:.75;font-size:13px;line-height:1.5}}td.notes{{min-width:220px;max-width:420px;white-space:normal;overflow-wrap:anywhere}}small{{display:block;opacity:.6;font-weight:400}}audio{{width:220px}}
details{{margin:12px 0;border:1px solid #8884;border-radius:8px;padding:4px 12px}}
summary{{cursor:pointer;font-weight:600;font-size:15px;padding:8px 0}}
summary span{{font-weight:400;opacity:.6;font-size:12px;margin-left:6px}}
.bar button{{font:inherit;margin-right:8px}}
header{{display:flex;align-items:center;gap:14px;flex-wrap:wrap}}h1{{font-size:17px;margin:0}}
.tabs{{display:inline-flex;gap:2px;padding:3px;border:1px solid #8884;border-radius:10px}}
.tabs a{{padding:5px 12px;border-radius:7px;color:inherit;opacity:.7;text-decoration:none;font-size:13px;font-weight:600}}
.tabs a:hover{{opacity:1}}.tabs a[aria-current=page]{{background:#2457d6;color:#fff;opacity:1}}
@media(prefers-color-scheme:dark){{.tabs a[aria-current=page]{{background:#7aa2ff;color:#141414}}}}</style>
<header><h1>Voice samples</h1><nav class=tabs aria-label=Pages><a href="/">Live</a>
<a href="/samples" aria-current=page>Samples</a><a href="/manage">Manage</a></nav></header>
<p>Same sentences under each model and voice. Each row is labelled with the model it came from;
times are generation time per sentence.</p>
<p class=bar><button onclick="document.querySelectorAll('details').forEach(d=>d.open=true)">Expand all</button>
<button onclick="document.querySelectorAll('details').forEach(d=>d.open=false)">Collapse all</button></p>
{sections}
<script>// play one sample at a time
document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>a!==e.target&&a.pause()),true)
</script>""")

    if SAMPLES.exists():
        app.mount("/samples/files", StaticFiles(directory=SAMPLES), name="samples")

    @app.get("/recordings/{name}")
    async def recording(name: str):
        """A live session's outbound audio (see HarnessSerializer record)."""
        from fastapi import HTTPException

        path = TRACE_DIR / name
        if not (name.startswith("session-") and name.endswith(".wav")) or path.parent != TRACE_DIR \
                or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="audio/wav")

    @app.get("/api/sessions")
    async def sessions():
        return {"active": sum(ACTIVE_SESSIONS.values()), **ACTIVE_SESSIONS}

    @app.get("/api/voices")
    async def voices():
        """Voices from every TTS backend that is up (Kokoro, OmniVoice)."""
        from voice_harness.core.tts import list_voices

        return {"voices": await list_voices(cfg.tts_backends), "default": cfg.tts_default}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        model = (websocket.query_params.get("model") or "").strip()[:200] or None
        voice = (websocket.query_params.get("voice") or "").strip()[:200] or None
        kind = (websocket.query_params.get("agent") or "").strip()
        # The page may pick the audition mode; any other agent is the server's choice.
        kind = kind if kind == "audition" and agent_kind != "fake" else agent_kind
        await run_session(websocket, kind, cfg, model=model, voice=voice)

    @app.websocket("/v1/realtime")
    async def realtime_ws(websocket: WebSocket):
        """OpenAI-Realtime-compatible voice session (web/realtime.py). Auth, when
        VH_SPEECH_API_KEY is set: an Authorization bearer header, or the
        ``openai-insecure-api-key.<key>`` subprotocol browsers use."""
        key = os.environ.get("VH_SPEECH_API_KEY", "").strip()
        protocols = [p.strip() for p in websocket.headers.get("sec-websocket-protocol", "").split(",") if p.strip()]
        if key:
            bearer = hmac.compare_digest(websocket.headers.get("authorization", "").encode(), f"Bearer {key}".encode())
            if not (bearer or f"openai-insecure-api-key.{key}" in protocols):
                await websocket.close(code=1008)
                return
        await websocket.accept(subprotocol="realtime" if "realtime" in protocols else None)
        q = websocket.query_params
        model = (q.get("model") or "").strip()[:200] or None
        voice = (q.get("voice") or "").strip()[:200] or None
        # ?agent=external: the client writes the replies; otherwise the server's agent.
        kind = "external" if q.get("agent") == "external" else (agent_kind if agent_kind != "audition" else "openai")
        # Turn patience / push to talk for this connection (core/turn.py; also session.update):
        #   ?patience=snappy|normal|patient  ?min_silence_ms=  ?max_silence_ms=  ?end_confidence=
        #   ?turn_detection=none  (push to talk: turns end on input_audio_buffer.commit)
        #   ?max_silence_incomplete_ms=  (wait for clearly unfinished sentences)
        #   ?min_volume=  ?vad_confidence=  ?start_ms=  (speech detection)
        #   ?aec=client  (the client cancels echo; see below)
        turn = {k: q.get(k) for k in SETTING_KEYS if q.get(k)}
        if q.get("turn_detection") == "none":
            turn["manual"] = True
        # ?aec=client: the client runs its own echo canceller, so don't drop turns for
        # sounding like the reply (only near-verbatim 6+ word runs of it; core/echo.py).
        if q.get("aec"):
            turn["aec"] = q.get("aec")
        # ?stt=<model id> (GET /v1/audio/transcription-models; also session.update
        # session.audio.input.transcription.model)
        stt = (q.get("stt") or "").strip() or None
        try:
            cfg.stt_models.resolve(stt)
        except UnknownSTTModel as e:
            await websocket.send_text(json.dumps({"type": "error", "error": {
                "type": "invalid_request_error", "code": "unknown_transcription_model", "param": "stt",
                "message": str(e)}}))
            await websocket.close(code=1008)
            return
        try:
            turn_settings(cfg.turn, turn)
        except ValueError as e:
            await websocket.send_text(json.dumps({"type": "error", "error": {
                "type": "invalid_request_error", "code": "invalid_turn_settings", "message": str(e)}}))
            await websocket.close(code=1008)
            return
        await run_session(websocket, kind, cfg, model=model, voice=voice,
                          realtime={"beta": q.get("compat") == "beta", "turn": turn, "stt": stt,
                                    "speaker": speaker_svc})

    return app


async def run_session(
    websocket: WebSocket,
    agent_kind: str,
    cfg: VoiceConfig,
    *,
    model: str | None = None,
    voice: str | None = None,
    realtime: dict | None = None,
) -> None:
    """One voice session. ``realtime`` ({"beta": bool}) speaks the OpenAI Realtime
    protocol (web/realtime.py) instead of the browser client's."""
    trace_path = TRACE_DIR / f"session-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    worker: PipelineWorker | None = None
    client_events = CLIENT_EVENTS
    if realtime is not None:
        from voice_harness.web.realtime import REALTIME_EVENTS

        client_events = REALTIME_EVENTS

    def echo(event: dict) -> None:
        if worker is not None and event["ev"] in client_events:
            msg = OutputTransportMessageUrgentFrame(message={"type": "trace", "event": event})
            asyncio.get_running_loop().create_task(worker.queue_frame(msg))

    trace = Trace(trace_path, echo=echo)
    tracker = TurnStateTracker(trace)
    # The bot audio exactly as sent to the browser, next to the trace (VH_RECORD_AUDIO=0 to stop).
    record = trace_path.with_suffix(".wav") if os.environ.get("VH_RECORD_AUDIO", "1") == "1" else None
    agent = make_agent(agent_kind, model, cfg)
    stt = SwitchableSTT(cfg.stt_models, (realtime or {}).get("stt"), trace=trace)
    turn_params = cfg.turn  # the live page: snappy defaults
    if realtime is not None:
        turn_params = turn_settings(dataclasses.replace(cfg.turn, partial_ms=REALTIME_PARTIAL_MS),
                                    realtime.get("turn") or {})
    if realtime is None:
        serializer = HarnessSerializer(
            record=record, on_rate_mismatch=lambda rate: trace.emit("audio_rate_mismatch", rate=rate)
        )
    else:
        from voice_harness.web.realtime import RealtimeSerializer, add_send_lead

        base_prompt = getattr(agent, "system_prompt", None)

        def on_session(session: dict) -> None:
            extra = (session.get("instructions") or "").strip()
            if base_prompt is not None:
                agent.system_prompt = base_prompt + (f"\n\n{extra}" if extra else "")
                trace.emit("realtime_session", instructions_chars=len(extra))

        serializer = RealtimeSerializer(
            model=getattr(agent, "model", None) or agent_kind,
            voice=voice or cfg.tts_default,
            send=websocket.send_text,
            beta=bool(realtime.get("beta")),
            on_session=on_session,
            external=agent if agent_kind == "external" else None,
            record_mic=trace_path.with_suffix(".mic.wav") if record else None,
            turn_params=turn_params,
            stt=stt,
            speaker=realtime.get("speaker"),
        )
        if agent_kind == "external":
            agent.notify = serializer.external_notify
        await websocket.send_text(serializer.session_created())
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_sample_rate=16000,
            audio_in_channels=1,
            audio_out_enabled=True,
            audio_out_sample_rate=24000,
            audio_out_channels=1,
            serializer=serializer,
        ),
    )
    if realtime is not None:
        add_send_lead(transport.output())
    pipeline = build_pipeline(
        transport_in=transport.input(),
        transport_out=transport.output(),
        bridge=agent,
        tracker=tracker,
        components=(components := default_components(cfg, voice=voice, trace=trace, stt=stt)),
        turn_params=turn_params,
    )
    if hasattr(agent, "current_voice"):
        agent.current_voice = components.tts.voice_spec
    if hasattr(agent, "on_event"):
        agent.on_event = lambda e: trace.emit("audition_marker", **e)
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
        enable_rtvi=False,
        cancel_on_idle_timeout=False,
        idle_timeout_secs=None,
    )

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(_transport, _ws):
        await worker.cancel()

    logger.info(f"session started; trace {trace_path}")
    trace.emit(
        "session_start",
        agent=agent_kind,
        model=getattr(agent, "model", None),
        voice=getattr(components.tts, "voice_spec", None),
        trace=str(trace_path),
    )
    # the turn settings in effect from the first turn (later changes trace "turn_settings" too)
    trace.emit("turn_settings", initial=True, **describe(turn_params))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    kind = "live" if realtime is None else "realtime"
    ACTIVE_SESSIONS[kind] += 1
    try:
        await runner.run()
    finally:
        ACTIVE_SESSIONS[kind] -= 1
        trace.emit("session_end")
        trace.close()
        if hasattr(serializer, "close"):
            serializer.close()
        close = getattr(agent, "close", None)
        if close is not None:
            await close()
        logger.info(f"session ended; trace {trace_path}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="voice-harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve the browser client")
    s.add_argument("--agent", choices=list(AGENT_KINDS), default="openai")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8770)
    s.add_argument("--ssl-certfile")
    s.add_argument("--ssl-keyfile")
    sub.add_parser("setup", help="detect this machine, recommend models, set them up", add_help=False)
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "setup":
        from voice_harness.platform_setup import cli

        raise SystemExit(cli(sys.argv[2:]))
    args = ap.parse_args()

    if args.agent == "openai":
        make_agent("openai")  # fail fast on missing config
    from voice_harness.platform_setup import TOKEN_FILE, admin_token

    admin_token()
    logger.info(f"saving setup choices on /manage needs the admin token in {TOKEN_FILE} "
                "(or: uv run voice-harness setup --token)")
    uvicorn.run(
        create_app(args.agent),
        host=args.host,
        port=args.port,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
        log_level="info",
    )


if __name__ == "__main__":
    main()
