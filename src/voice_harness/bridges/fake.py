"""Scripted agent for tests and replay fixtures."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field


@dataclass
class FakeAgent:
    """Replies with scripted text, streamed in chunks with configurable delays.

    ``reply`` maps the user text to a reply (default: echo). Every call is
    recorded in ``calls`` so tests can assert what the agent was asked.
    """

    reply: Callable[[str], str] = lambda text: f"You said: {text}"
    first_delay: float = 0.3
    chunk_delay: float = 0.02
    chunk_words: int = 3
    calls: list[tuple] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self._pending: dict[int, str] = {}
        self._cancelled: set[int] = set()

    async def send_user_turn(self, text: str, turn_id: int) -> None:
        self.calls.append(("send", turn_id, text))
        self._cancelled.discard(turn_id)
        self._pending[turn_id] = text

    async def replies(self, turn_id: int) -> AsyncIterator[str]:
        text = self._pending.pop(turn_id, "")
        reply = self.reply(text)
        await asyncio.sleep(self.first_delay)
        words = reply.split(" ")
        for i in range(0, len(words), self.chunk_words):
            if turn_id in self._cancelled:
                return
            sep = " " if i + self.chunk_words < len(words) else ""
            yield " ".join(words[i : i + self.chunk_words]) + sep
            await asyncio.sleep(self.chunk_delay)
        self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]

    async def cancel(self, turn_id: int) -> None:
        self.calls.append(("cancel", turn_id))
        self._cancelled.add(turn_id)

    async def interrupted(self, turn_id: int, heard: str) -> None:
        self.calls.append(("interrupted", turn_id, heard))
