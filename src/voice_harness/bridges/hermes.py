"""AgentBridge for Hermes via its gateway runs API (POST /v1/runs + SSE events).

Configuration (env or constructor):
  VH_HERMES_URL   default http://127.0.0.1:8642
  VH_HERMES_ENV   file holding API_SERVER_KEY (default ~/Projects/hermes_agent/.env);
                  the key is read at start-up and never copied anywhere

One voice conversation is one Hermes session (``session_id``), so it appears in
the Hermes web UI. The runs API does not load a session's history, so the bridge
sends its own (bridges/history.py: cancelled turns leave no trace, interrupted
replies are recorded as heard); Hermes stores only each run's new messages.

Events from the run's SSE stream:
  message.delta        -> reply text (yielded from ``replies``)
  run.completed        -> end of reply (its ``output`` is used if no deltas came)
  run.failed           -> RuntimeError
  run.cancelled        -> end of reply
  everything else      -> ``on_event(turn_id, event)`` (tool progress, approvals);
                          with no approval handler, approvals are denied so a run
                          can never hang waiting for an answer.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from voice_harness.bridges.history import ConversationHistory

DEFAULT_URL = "http://127.0.0.1:8642"
DEFAULT_ENV = Path.home() / "Projects" / "hermes_agent" / ".env"

EventHandler = Callable[[int, dict[str, Any]], Awaitable[None]]


def read_hermes_key(env_file: str | Path | None = None) -> str:
    path = Path(env_file or os.environ.get("VH_HERMES_ENV") or DEFAULT_ENV)
    for line in path.read_text().splitlines():
        if line.startswith("API_SERVER_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise ValueError(f"API_SERVER_KEY not found in {path}")


class HermesBridge:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        session_id: str | None = None,
        on_event: EventHandler | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_history_turns: int = 30,
    ):
        self.base_url = (base_url or os.environ.get("VH_HERMES_URL") or DEFAULT_URL).rstrip("/")
        key = api_key if api_key is not None else read_hermes_key()
        self._http = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(15.0, read=None),  # runs can take minutes; SSE sends keepalives
            transport=transport,
        )
        self.session_id = session_id or time.strftime("voice-%Y%m%d-%H%M%S")
        self.on_event = on_event
        self.history = ConversationHistory(max_turns=max_history_turns)
        self._runs: dict[int, str] = {}  # turn -> run_id while the run is live
        self._cancelled: set[int] = set()
        self.model = "hermes"  # shown in traces; Hermes picks its own model

    # -- AgentBridge -------------------------------------------------------
    async def send_user_turn(self, text: str, turn_id: int) -> None:
        self._cancelled.discard(turn_id)
        history = self.history.messages()
        self.history.begin(turn_id, text)
        r = await self._http.post(
            f"{self.base_url}/v1/runs",
            json={"input": text, "session_id": self.session_id, "conversation_history": history},
        )
        if r.status_code >= 400:
            raise RuntimeError(f"Hermes HTTP {r.status_code}: {r.text[:300]}")
        self._runs[turn_id] = r.json()["run_id"]

    async def replies(self, turn_id: int) -> AsyncIterator[str]:
        run_id = self._runs.get(turn_id)
        turn = self.history.pending(turn_id)
        if run_id is None or turn is None:
            return
        got_text = False
        try:
            async with self._http.stream("GET", f"{self.base_url}/v1/runs/{run_id}/events") as r:
                if r.status_code >= 400:
                    raise RuntimeError(f"Hermes events HTTP {r.status_code}: {(await r.aread())[:300]!r}")
                async for event in _sse_events(r.aiter_lines()):
                    if turn_id in self._cancelled or turn.heard is not None:
                        return
                    kind = event.get("event")
                    if kind == "message.delta":
                        delta = event.get("delta") or ""
                        if delta:
                            got_text = True
                            turn.reply += delta
                            yield delta
                    elif kind == "run.completed":
                        output = event.get("output") or ""
                        if not got_text and output:
                            turn.reply = output
                            yield output
                        break
                    elif kind == "run.failed":
                        raise RuntimeError(f"Hermes run failed: {event.get('error')}")
                    elif kind == "run.cancelled":
                        return
                    else:
                        await self._dispatch(turn_id, event)
        finally:
            self._runs.pop(turn_id, None)
        if turn_id not in self._cancelled and turn.heard is None:
            self.history.commit(turn)

    async def cancel(self, turn_id: int) -> None:
        """The user continued their turn: stop the run, forget the turn."""
        self._cancelled.add(turn_id)
        self.history.cancel(turn_id)
        await self.stop(turn_id)

    async def interrupted(self, turn_id: int, heard: str) -> None:
        """A confirmed barge-in: keep what was heard, stop whatever is still running."""
        self.history.interrupted(turn_id, heard)
        await self.stop(turn_id)

    # -- Hermes-specific -----------------------------------------------------
    async def stop(self, turn_id: int) -> bool:
        run_id = self._runs.get(turn_id)
        if run_id is None:
            return False
        try:
            r = await self._http.post(f"{self.base_url}/v1/runs/{run_id}/stop")
            return r.status_code < 400
        except httpx.HTTPError:
            return False

    async def approve(self, turn_id: int, choice: str) -> bool:
        """Answer a pending approval: "once", "session", "always" or "deny"."""
        run_id = self._runs.get(turn_id)
        if run_id is None:
            return False
        r = await self._http.post(f"{self.base_url}/v1/runs/{run_id}/approval", json={"choice": choice})
        return r.status_code < 400

    async def _dispatch(self, turn_id: int, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            await self.on_event(turn_id, event)
        elif event.get("event") == "approval.request":
            await self.approve(turn_id, "deny")

    async def close(self) -> None:
        await self._http.aclose()


async def _sse_events(lines: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    """``data: {json}`` lines -> dicts (comments, keepalives and blanks skipped)."""
    async for line in lines:
        if not line.startswith("data:"):
            continue
        try:
            event = json.loads(line[5:].strip())
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event
