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
Both carry ``say_id`` when the turn was an unprompted ``say``.

Unprompted speech (``say``): the client can speak without a user turn, e.g. to
announce that background work finished. ``say(id, text, done)`` queues it; the
pipeline starts it as a turn of the agent's own once the session is idle (never
over the user or another reply) via ``bind_say``, and it is spoken, interrupted
and cancelled exactly like a reply.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Awaitable, Callable

from voice_harness.bridges.base import SPEAK_NOW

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
        self._says: dict[str, asyncio.Queue] = {}  # queued, not started yet
        self._say_of_turn: dict[int, str] = {}
        self._started: set[str] = set()  # say ids already started (finished or cancelled)
        self._closed: set[str] = set()  # say ids whose text is complete

    # ---- AgentBridge -------------------------------------------------------------
    async def send_user_turn(self, text: str, turn_id: int) -> None:
        self._say_of_turn.pop(turn_id, None)  # a say the user talked over became their turn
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
            await self.notify("turn_cancelled", turn_id, say_id=self._say_of_turn.get(turn_id))

    async def interrupted(self, turn_id: int, heard: str) -> None:
        if self.notify is not None:
            await self.notify("interrupted", turn_id, heard=heard, say_id=self._say_of_turn.get(turn_id))

    # ---- unprompted speech ---------------------------------------------------------
    def say(self, say_id: str, text: str = "", done: bool = True) -> bool | None:
        """Queue text for the unprompted utterance ``say_id``. Returns True when this
        creates it (the pipeline must be asked to start it), False when it adds to one
        not yet finished, None when ``say_id`` is already finished or unknown-and-empty."""
        if say_id in self._closed:
            return None
        q = self._says.get(say_id)
        created = False
        if q is None:
            turn = next((t for t, s in self._say_of_turn.items() if s == say_id), None)
            q = self._queues.get(turn) if turn is not None else None
            if q is None:
                if say_id in self._started or (done and not text):
                    return None
                q = self._says[say_id] = asyncio.Queue()
                created = True
        if text:
            q.put_nowait(text)
        if done:
            q.put_nowait(_DONE)
            self._closed.add(say_id)
        return created

    def bind_say(self, say_id: str, turn_id: int) -> bool:
        """Start a queued say as ``turn_id``: replies(turn_id) then yields its text."""
        q = self._says.pop(say_id, None)
        if q is None:
            return False
        self._queues[turn_id] = q
        self._say_of_turn[turn_id] = say_id
        self._started.add(say_id)
        return True

    # ---- fed by the client -------------------------------------------------------
    def feed(self, text: str, turn_id: int | None = None, flush: bool = False) -> bool:
        """Queue reply text for ``turn_id`` (default: the current turn); ``flush`` speaks
        the text so far at once. False if that turn is not waiting for a reply (cancelled,
        finished, or never existed)."""
        if turn_id in self._say_of_turn:
            return False  # a say is fed with say(), not as a reply
        q = self._queues.get(self.current if turn_id is None else turn_id)
        if q is None or not (text or flush):
            return False
        if text:
            q.put_nowait(text)
        if flush:
            q.put_nowait(SPEAK_NOW)
        return True

    def finish(self, turn_id: int | None = None) -> bool:
        if turn_id in self._say_of_turn:
            return False
        q = self._queues.get(self.current if turn_id is None else turn_id)
        if q is None:
            return False
        q.put_nowait(_DONE)
        return True
