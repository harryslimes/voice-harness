"""Frames the harness adds to Pipecat."""

from __future__ import annotations

from dataclasses import dataclass, field

from pipecat.frames.frames import (
    ControlFrame,
    DataFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    SystemFrame,
)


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


@dataclass
class VoiceSwitchFrame(ControlFrame):
    """Change the TTS voice at this point in the reply. Ordered with the reply text and
    not dropped by interruptions, so the agent's idea of the current voice stays true."""

    voice: str = ""
    interruptible: bool = field(default=False, init=False)


@dataclass
class SegmentEndFrame(LLMFullResponseEndFrame):
    """Ends one voice's part of a reply, so the TTS service speaks the text so far before
    a voice switch. Playback treats the reply as continuing."""


@dataclass
class SegmentStartFrame(LLMFullResponseStartFrame):
    """Starts the next voice's part of a reply (see SegmentEndFrame)."""


@dataclass
class SpeakNowFrame(DataFrame):
    """Speak the reply text held so far now (the text processor releases what it holds),
    instead of waiting for more text to confirm a sentence end. Sent when a reply pauses
    right after a sentence ("On it." while the agent thinks) or the client asks to flush."""
