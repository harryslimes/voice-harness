"""Web server: serves the browser client and runs one pipeline per WebSocket.

    uv run voice-harness serve --agent openai         # needs VH_AGENT_* env
    uv run voice-harness serve --agent fake           # scripted echo agent

Browsers only allow the microphone on https:// or http://localhost. From
another machine on the tailnet either forward the port over SSH
(ssh -L 8770:localhost:8770 gx10, then open http://localhost:8770) or serve
over HTTPS (--ssl-certfile/--ssl-keyfile, e.g. from `tailscale cert`).

Each session writes a trace to traces/session-<time>.jsonl; watch it with
    uv run python -m voice_harness.debug.live traces/session-....jsonl --tail
"""

from __future__ import annotations

import argparse
import asyncio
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
from voice_harness.debug.trace import Trace
from voice_harness.web.serializer import HarnessSerializer

STATIC = Path(__file__).parent / "web" / "static"
TRACE_DIR = Path(os.environ.get("VH_TRACE_DIR", "traces"))

# Trace events forwarded to the browser (the rest stay in the file).
CLIENT_EVENTS = {
    "state", "stt_interim", "stt_final", "reply_end", "continuation", "barge_in",
    "interruption_confirmed", "interruption_discarded", "agent_error", "bridge_send",
    "bridge_interrupted", "agent_model", "tts_voice",
}
MODELS_TTL_S = 60.0


def make_agent(kind: str, model: str | None = None) -> AgentBridge:
    if kind == "openai":
        from voice_harness.bridges.openai_compat import OpenAICompatAgent

        return OpenAICompatAgent(model=model or None)
    if kind == "fake":
        return FakeAgent(
            reply=lambda t: f"You said: {t}. This is the scripted test agent talking back to you.",
        )
    raise ValueError(f"unknown agent {kind!r}")


def create_app(agent_kind: str, cfg: VoiceConfig | None = None) -> FastAPI:
    cfg = cfg or VoiceConfig()
    app = FastAPI(title="voice-harness")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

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
        await run_session(websocket, agent_kind, cfg, model=model, voice=voice)

    return app


async def run_session(
    websocket: WebSocket,
    agent_kind: str,
    cfg: VoiceConfig,
    *,
    model: str | None = None,
    voice: str | None = None,
) -> None:
    trace_path = TRACE_DIR / f"session-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    worker: PipelineWorker | None = None

    def echo(event: dict) -> None:
        if worker is not None and event["ev"] in CLIENT_EVENTS:
            msg = OutputTransportMessageUrgentFrame(message={"type": "trace", "event": event})
            asyncio.get_running_loop().create_task(worker.queue_frame(msg))

    trace = Trace(trace_path, echo=echo)
    tracker = TurnStateTracker(trace)
    agent = make_agent(agent_kind, model)
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_sample_rate=16000,
            audio_in_channels=1,
            audio_out_enabled=True,
            audio_out_sample_rate=24000,
            audio_out_channels=1,
            serializer=HarnessSerializer(),
        ),
    )
    pipeline = build_pipeline(
        transport_in=transport.input(),
        transport_out=transport.output(),
        bridge=agent,
        tracker=tracker,
        components=(components := default_components(cfg, voice=voice, trace=trace)),
        turn_params=cfg.turn,
    )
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
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        trace.emit("session_end")
        trace.close()
        close = getattr(agent, "close", None)
        if close is not None:
            await close()
        logger.info(f"session ended; trace {trace_path}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="voice-harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve the browser client")
    s.add_argument("--agent", choices=["openai", "fake"], default="openai")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8770)
    s.add_argument("--ssl-certfile")
    s.add_argument("--ssl-keyfile")
    args = ap.parse_args()

    if args.agent == "openai":
        make_agent("openai")  # fail fast on missing config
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
