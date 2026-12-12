"""The turn state machine.

One tracker per session is shared by the processors that observe the events
(turn processor, agent bridge, playback observer). They report events; the
tracker owns the current state, rejects transitions that are not in the table,
writes every transition to the trace and attaches per-turn timings.

States (ported from Muse; PROCESSING_LLM is PROCESSING_AGENT here):

  IDLE              nothing happening
  LISTENING         user is speaking (VAD active) in an open turn
  PROCESSING_STT    user paused; waiting on SmartTurn and/or the whole-turn STT
  PROCESSING_AGENT  turn sent to the agent, no reply text yet
  GENERATING        reply text arriving, no audio playing yet
  SPEAKING          reply audio playing
  INTERRUPTED       user barged in over the reply (transient: -> LISTENING)

Triggers are the event names that caused each transition; ``continuation``
(user resumed before any reply audio played) and ``barge_in`` (user spoke over
reply audio) are distinct so the trace tells them apart.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from voice_harness.core.echo import EchoGuard
from voice_harness.debug.trace import Trace


class State(StrEnum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    PROCESSING_STT = "PROCESSING_STT"
    PROCESSING_AGENT = "PROCESSING_AGENT"
    GENERATING = "GENERATING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"


S = State

# (from, trigger) -> to. Anything not listed is ignored and traced as
# "state_ignored", which is how impossible orderings show up in a trace
# instead of silently corrupting the state.
TRANSITIONS: dict[tuple[State, str], State] = {
    (S.IDLE, "vad_start"): S.LISTENING,
    (S.LISTENING, "vad_stop"): S.PROCESSING_STT,
    (S.PROCESSING_STT, "vad_start"): S.LISTENING,  # resumed before turn ended
    (S.PROCESSING_STT, "user_turn"): S.PROCESSING_AGENT,
    (S.IDLE, "agent_opens"): S.PROCESSING_AGENT,  # the agent speaks first (bridge.opening)
    (S.IDLE, "agent_says"): S.PROCESSING_AGENT,  # unprompted speech (bridge.bind_say)
    (S.PROCESSING_STT, "empty_turn"): S.IDLE,
    (S.IDLE, "commit"): S.PROCESSING_STT,  # push to talk: the client ends the turn
    (S.LISTENING, "commit"): S.PROCESSING_STT,
    (S.PROCESSING_STT, "commit"): S.PROCESSING_STT,
    (S.LISTENING, "cleared"): S.IDLE,  # push to talk: input_audio_buffer.clear
    (S.PROCESSING_STT, "cleared"): S.IDLE,
    (S.PROCESSING_AGENT, "continuation"): S.LISTENING,
    (S.GENERATING, "continuation"): S.LISTENING,
    (S.PROCESSING_AGENT, "first_text"): S.GENERATING,
    (S.PROCESSING_AGENT, "bot_started"): S.SPEAKING,
    (S.GENERATING, "bot_started"): S.SPEAKING,
    (S.PROCESSING_AGENT, "reply_silent"): S.IDLE,  # reply had nothing to speak
    (S.GENERATING, "reply_silent"): S.IDLE,
    (S.PROCESSING_AGENT, "agent_error"): S.IDLE,
    (S.GENERATING, "agent_error"): S.IDLE,
    (S.SPEAKING, "reply_done"): S.IDLE,
    (S.SPEAKING, "barge_in"): S.INTERRUPTED,
    (S.INTERRUPTED, "user_speaking"): S.LISTENING,
}

# States in which reply audio has not yet played, so new speech continues the
# user's turn rather than interrupting the agent.
CONTINUATION_STATES = frozenset({S.PROCESSING_AGENT, S.GENERATING})


class TurnStateTracker:
    def __init__(self, trace: Trace):
        self.trace = trace
        self.state = State.IDLE
        self._entered_at = trace.now()
        self._marks: dict[str, float] = {}
        # Reply bookkeeping shared by the agent bridge and playback observer.
        self.reply_finished: set[int] = set()  # turns whose reply text has all arrived
        self.heard: dict[int, list[str]] = {}  # text whose audio reached the output
        self.echo = EchoGuard()  # our recent speech, to drop it if the mic picks it up

    # -- turn ids -------------------------------------------------------
    @property
    def turn(self) -> int:
        return self.trace.turn

    def new_turn(self) -> int:
        self.trace.turn += 1
        self._marks = {}
        return self.trace.turn

    # -- timing marks ---------------------------------------------------
    def mark(self, name: str) -> None:
        """Record when something happened in this turn (used for timings)."""
        self._marks[name] = self.trace.now()

    def since(self, name: str) -> float | None:
        if name not in self._marks:
            return None
        return round((self.trace.now() - self._marks[name]) * 1000, 1)

    # -- transitions ----------------------------------------------------
    def fire(self, trigger: str, **data: Any) -> bool:
        """Apply ``trigger``. Returns True if the state changed."""
        to = TRANSITIONS.get((self.state, trigger))
        if to is None:
            self.trace.emit("state_ignored", state=self.state.value, trigger=trigger)
            return False
        prev = self.state
        now = self.trace.now()
        timings = self._timings(prev, to)
        self.trace.emit(
            "state",
            **{
                "from": prev.value,
                "to": to.value,
                "trigger": trigger,
                "in_state_ms": round((now - self._entered_at) * 1000, 1),
            },
            **timings,
            **data,
        )
        self.state = to
        self._entered_at = now
        self.mark(to.value)
        return True

    def _timings(self, prev: State, to: State) -> dict[str, float]:
        t: dict[str, float] = {}
        if to is S.SPEAKING:
            # user's last speech ended -> first reply audio
            if (ms := self.since("last_vad_stop")) is not None:
                t["end_to_end_ms"] = ms
            if (ms := self.since("turn_sent")) is not None:
                t["agent_to_audio_ms"] = ms
        if to is S.GENERATING and (ms := self.since("turn_sent")) is not None:
            t["agent_first_text_ms"] = ms
        if to is S.IDLE and (ms := self.since("turn_start")) is not None:
            t["turn_total_ms"] = ms
        return t
