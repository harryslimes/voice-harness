"""Frames the harness adds to Pipecat."""

from __future__ import annotations

from dataclasses import dataclass

from pipecat.frames.frames import DataFrame, SystemFrame


@dataclass
class UserTurnFrame(DataFrame):
    """A finished user turn: the whole-turn transcript, ready for the agent."""

    turn_id: int = 0
    text: str = ""


@dataclass
class ContinuationFrame(SystemFrame):
    """User resumed speaking before any reply audio played.

    The agent's work on ``turn_id`` is cancelled; the turn re-opens and its
    next transcript replaces the one already sent.
    """

    turn_id: int = 0


@dataclass
class BargeInFrame(SystemFrame):
    """User spoke over reply audio for ``turn_id``. Speech stops; the agent is
    told what was heard only once a transcript confirms the interruption."""

    turn_id: int = 0


@dataclass
class InterruptionResolvedFrame(SystemFrame):
    """Outcome of a held-back barge-in: ``confirmed`` once the new turn yields a
    transcript, not confirmed if it turned out empty (cough, echo, VAD blip)."""

    turn_id: int = 0
    confirmed: bool = False
