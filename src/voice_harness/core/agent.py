"""Agent side: sends user turns to an AgentBridge and streams its reply to TTS."""

from __future__ import annotations

import asyncio
import re

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputTransportMessageFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_harness.bridges.base import AgentBridge, InterruptAware, SpeakNow, VoiceSwitch
from voice_harness.core.frames import (
    BargeInFrame,
    ContinuationFrame,
    InterruptionResolvedFrame,
    SegmentEndFrame,
    SegmentStartFrame,
    SpeakNowFrame,
    UserTurnFrame,
    VoiceSwitchFrame,
)
from voice_harness.core.state import State, TurnStateTracker

# A reply that pauses this long right after a sentence end has that sentence spoken
# now: the sentence splitter would otherwise wait for the next sentence to start.
SPEAK_NOW_IDLE_S = 0.15
_ENDS_SENTENCE = re.compile(r"[.!?…][\"'”’)\]]*\s*$")


class AgentBridgeProcessor(FrameProcessor):
    def __init__(self, *, bridge: AgentBridge, tracker: TurnStateTracker, **kwargs):
        super().__init__(**kwargs)
        self._bridge = bridge
        self._tracker = tracker
        self._trace = tracker.trace
        self._pumps: dict[int, asyncio.Task] = {}
        self._muted: set[int] = set()  # barged-in turns: keep draining, stop speaking
        self._says: list[str] = []  # unprompted utterances waiting for the session to be idle
        self._say_task: asyncio.Task | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, UserTurnFrame):
            await self._start_turn(frame.turn_id, frame.text)
            return
        if isinstance(frame, ContinuationFrame):
            await self._cancel(frame.turn_id, reason="continuation")
        elif isinstance(frame, BargeInFrame):
            self._muted.add(frame.turn_id)
            self._trace.emit("reply_muted", turn=frame.turn_id)
        elif isinstance(frame, InterruptionResolvedFrame):
            await self._resolve_interruption(frame)
        elif isinstance(frame, InputTransportMessageFrame):
            self._handle_client_message(frame.message)
        elif isinstance(frame, (EndFrame, CancelFrame)):
            for task in list(self._pumps.values()):
                task.cancel()
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame) and getattr(self._bridge, "opening", None):
            self.create_task(self._open(), "agent-opens")

    async def _open(self) -> None:
        """Bridges with an ``opening`` instruction speak first: a turn of their own,
        started from IDLE, whose 'user' text is that instruction."""
        if self._tracker.state is not State.IDLE:
            return  # the user got in first
        turn_id = self._tracker.new_turn()
        self._trace.emit("agent_opens", turn=turn_id)
        self._tracker.fire("agent_opens")
        await self._start_turn(turn_id, self._bridge.opening)

    async def _run_says(self) -> None:
        """Speak queued unprompted utterances, each as a turn of the agent's own
        started from IDLE: never over the user, a pending turn or another reply."""
        while self._says:
            while self._tracker.state is not State.IDLE:
                await asyncio.sleep(0.05)
            say_id = self._says.pop(0)
            turn_id = self._tracker.new_turn()
            if not self._bridge.bind_say(say_id, turn_id):
                continue
            self._trace.emit("agent_says", turn=turn_id, say_id=say_id)
            self._tracker.fire("agent_says")
            self._muted.discard(turn_id)
            self._tracker.reply_finished.discard(turn_id)
            self._tracker.heard[turn_id] = []
            self._pumps[turn_id] = self.create_task(self._pump(turn_id), f"say-{turn_id}")

    def _handle_client_message(self, msg: object) -> None:
        """Client control messages. ``set_model`` switches the agent's model for
        the next turn; the conversation history carries over. ``set_voice`` is
        handled by the TTS service; agents that track their voice are told too."""
        if (isinstance(msg, dict) and msg.get("type") == "agent_say" and msg.get("id")
                and hasattr(self._bridge, "bind_say")):
            self._says.append(str(msg["id"]))
            if self._say_task is None or self._say_task.done():
                self._say_task = self.create_task(self._run_says(), "agent-says")
            return
        if isinstance(msg, dict) and msg.get("type") == "set_voice" and msg.get("voice"):
            if hasattr(self._bridge, "current_voice"):
                self._bridge.current_voice = str(msg["voice"])[:200]
            return
        if not isinstance(msg, dict) or msg.get("type") != "set_model":
            return
        model = str(msg.get("model") or "").strip()[:200]
        if model and hasattr(self._bridge, "model"):
            self._bridge.model = model
            self._trace.emit("agent_model", model=model)

    async def _start_turn(self, turn_id: int, text: str) -> None:
        self._muted.discard(turn_id)
        self._tracker.reply_finished.discard(turn_id)
        self._tracker.heard[turn_id] = []
        self._trace.emit("bridge_send", turn=turn_id, text=text)
        try:
            await self._bridge.send_user_turn(text, turn_id)
        except Exception as e:  # noqa: BLE001 - any agent failure ends the turn
            self._trace.emit("agent_error", turn=turn_id, error=f"{type(e).__name__}: {e}")
            self._tracker.fire("agent_error")
            return
        self._pumps[turn_id] = self.create_task(self._pump(turn_id), f"pump-{turn_id}")

    async def _pump(self, turn_id: int) -> None:
        parts: list[str] = []
        first = True
        idle: asyncio.Task | None = None

        async def speak_if_idle():
            await asyncio.sleep(SPEAK_NOW_IDLE_S)
            await self.push_frame(SpeakNowFrame())

        try:
            await self.push_frame(LLMFullResponseStartFrame())
            async for delta in self._bridge.replies(turn_id):
                if idle is not None:
                    idle.cancel()
                    idle = None
                if isinstance(delta, VoiceSwitch):
                    await self._switch_voice(turn_id, delta.voice)
                    continue
                if isinstance(delta, SpeakNow):
                    if turn_id not in self._muted:
                        await self.push_frame(SpeakNowFrame())
                    continue
                parts.append(delta)
                if turn_id in self._muted:
                    continue
                if first:
                    first = False
                    self._trace.emit("reply_first_text", turn=turn_id)
                    self._tracker.fire("first_text")
                await self.push_frame(LLMTextFrame(text=delta))
                if _ENDS_SENTENCE.search("".join(parts)[-12:]):
                    idle = asyncio.get_running_loop().create_task(speak_if_idle())
        except asyncio.CancelledError:
            self._trace.emit("reply_cancelled", turn=turn_id, chars=len("".join(parts)))
            raise
        except Exception as e:  # noqa: BLE001
            self._trace.emit("agent_error", turn=turn_id, error=f"{type(e).__name__}: {e}")
            self._tracker.fire("agent_error")
            return
        finally:
            if idle is not None:
                idle.cancel()
            self._pumps.pop(turn_id, None)
        muted = turn_id in self._muted
        self._tracker.reply_finished.add(turn_id)
        self._trace.emit("reply_end", turn=turn_id, text="".join(parts), muted=muted or None)
        if not muted:
            await self.push_frame(LLMFullResponseEndFrame())

    async def _switch_voice(self, turn_id: int, voice: str) -> None:
        """Speak the reply so far in the old voice, then carry on in ``voice``. A muted
        (barged-in) reply still switches, so the agent's idea of the voice stays true."""
        self._trace.emit("agent_voice_switch", turn=turn_id, voice=voice)
        if turn_id in self._muted:
            await self.push_frame(VoiceSwitchFrame(voice=voice))
            return
        await self.push_frame(SegmentEndFrame())
        await self.push_frame(VoiceSwitchFrame(voice=voice))
        await self.push_frame(SegmentStartFrame())

    async def _cancel(self, turn_id: int, *, reason: str) -> None:
        task = self._pumps.pop(turn_id, None)
        if task is not None:
            await self.cancel_task(task)
        self._trace.emit("bridge_cancel", turn=turn_id, reason=reason)
        await self._bridge.cancel(turn_id)

    async def _resolve_interruption(self, frame: InterruptionResolvedFrame) -> None:
        if not frame.confirmed:
            return  # reply stands as delivered; nothing to tell the agent
        heard = "".join(self._tracker.heard.get(frame.turn_id, [])).strip()
        self._trace.emit("bridge_interrupted", turn=frame.turn_id, heard=heard)
        if isinstance(self._bridge, InterruptAware):
            await self._bridge.interrupted(frame.turn_id, heard)
