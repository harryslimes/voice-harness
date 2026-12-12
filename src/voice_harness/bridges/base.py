"""The AgentBridge protocol: everything the harness needs from an agent."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class VoiceSwitch:
    """Yielded by ``replies`` between text chunks: speak what follows in ``voice``
    (``"backend|voice_id"``)."""

    voice: str


class SpeakNow:
    """Yielded by ``replies`` between text chunks: speak the text so far now."""


SPEAK_NOW = SpeakNow()


@runtime_checkable
class AgentBridge(Protocol):
    """An agent is a black box that takes user turns and streams back text.

    ``turn_id`` identifies a user turn. The same id may be sent again after a
    ``cancel`` when the user continued speaking (continuation): the new text
    replaces the cancelled one, which should leave no trace in the agent's
    history.
    """

    async def send_user_turn(self, text: str, turn_id: int) -> None:
        """Start the agent working on a user turn."""
        ...

    def replies(self, turn_id: int) -> AsyncIterator[str | VoiceSwitch]:
        """Stream the reply text for ``turn_id``; ends when the reply is complete.
        Agents that choose their voice may also yield ``VoiceSwitch`` items."""
        ...

    async def cancel(self, turn_id: int) -> None:
        """Abandon ``turn_id`` (the user continued their turn). Idempotent."""
        ...


@runtime_checkable
class InterruptAware(Protocol):
    """Optional: told what the user actually heard of a reply they cut off."""

    async def interrupted(self, turn_id: int, heard: str) -> None: ...


@runtime_checkable
class StatusAware(Protocol):
    """Optional: a short "still working" line for long turns, or None."""

    async def status(self, turn_id: int) -> str | None: ...
