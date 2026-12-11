"""External agent: the reply text comes from the client, not from a model we call.

Used by the Realtime endpoint with ``?agent=external``: the harness only listens
(VAD, Smart Turn, Parakeet) and speaks (our TTS voices). When a user turn is
complete the client is sent its transcript; the client streams back the reply
text and the harness speaks it, sentence by sentence as it arrives. Barge-in and
continuations work as for any agent: the client is told which turn was dropped
and what the user actually heard of a cut-off reply.

``notify(event, turn_id, **fields)`` is the client-facing side (set by the server):
  "turn_cancelled"   the user kept talking: this turn's text is superseded
  "interrupted"      the user cut the reply off; ``heard`` is what was played
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Awaitable, Callable

# How long to wait for the client's first (and each next) piece of reply text.
# Generous: the client's agent may run tools before it says anything.
WAIT_S = float(os.environ.get("VH_EXTERNAL_TIMEOUT_S", "600"))
_DONE = object()


class ExternalAgent:
    model = "external"

    def __init__(self, wait_s: float = WAIT_S):
        self.wait_s = wait_s
        self._queues: dict[int, asyncio.Queue] = {}
        self.current: int | None = None  # the turn waiting for (or receiving) a reply
        self.notify: Callable[..., Awaitable[None]] | None = None

    # ---- AgentBridge -------------------------------------------------------------
    async def send_user_turn(self, text: str, turn_id: int) -> None:
        self._queues[turn_id] = asyncio.Queue()
        self.current = turn_id

    async def replies(self, turn_id: int) -> AsyncIterator[str]:
        q = self._queues.get(turn_id)
        if q is None:
            return
        try:
            while True:
                try:
                    item = await asyncio.wait_for(q.get(), self.wait_s)
                except TimeoutError:
                    raise TimeoutError(f"no reply text from the client within {self.wait_s:.0f} s") from None
                if item is _DONE:
                    return
                yield item
        finally:
            self._queues.pop(turn_id, None)
            if self.current == turn_id:
                self.current = None

    async def cancel(self, turn_id: int) -> None:
        q = self._queues.pop(turn_id, None)
        if q is not None:
            q.put_nowait(_DONE)
        if self.current == turn_id:
            self.current = None
        if self.notify is not None:
            await self.notify("turn_cancelled", turn_id)

    async def interrupted(self, turn_id: int, heard: str) -> None:
        if self.notify is not None:
            await self.notify("interrupted", turn_id, heard=heard)

    # ---- fed by the client -------------------------------------------------------
    def feed(self, text: str, turn_id: int | None = None) -> bool:
        """Queue reply text for ``turn_id`` (default: the current turn). False if that
        turn is not waiting for a reply (cancelled, finished, or never existed)."""
        q = self._queues.get(self.current if turn_id is None else turn_id)
        if q is None or not text:
            return False
        q.put_nowait(text)
        return True

    def finish(self, turn_id: int | None = None) -> bool:
        q = self._queues.get(self.current if turn_id is None else turn_id)
        if q is None:
            return False
        q.put_nowait(_DONE)
        return True
