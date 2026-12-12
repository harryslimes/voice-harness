"""User side of the conversation: VAD, SmartTurn, turn audio, STT, continuation, barge-in.

One processor owns everything that decides what the user said and when they
finished, so the logic reads top to bottom instead of bouncing frames up and
down the pipeline (Muse's MuseFlushSTTFrame / MuseContinueTurnFrame dance).

Per audio frame:
  - VAD (public ``VADAnalyzer.analyze_audio``) -> vad_start / vad_stop edges.
  - Every frame goes into SmartTurn's buffer (``append_audio``); its silence
    timeout can end a turn on its own.
  - Speech segments (with pre-roll) accumulate into the turn's audio.

On vad_stop: an interim transcript of the segment is requested in the
background, and SmartTurn's model is asked whether the turn is over.

On end of turn: the *whole* turn's audio is transcribed in a background task
(never on the frame path, so VAD keeps running and the user can resume). Every
flush ends in exactly one outcome: a ``UserTurnFrame`` (-> PROCESSING_AGENT) or
an ``empty_turn`` with a reason (-> IDLE). A flush the user overtook by
speaking again is discarded by sequence number.

On vad_start, the tracker's state decides what speech means:
  IDLE              new turn
  PROCESSING_STT    user resumed before the turn ended; keep accumulating
  PROCESSING_AGENT  continuation: cancel the agent, re-open the turn, and
  GENERATING          re-transcribe all of it when it ends
  SPEAKING          barge-in: stop speech, start a new turn, hold the
                      interrupted reply until a transcript confirms it
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, replace

from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, EndOfTurnState
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADState
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup

from voice_harness.core.frames import (
    BargeInFrame,
    ContinuationFrame,
    InterruptionResolvedFrame,
    UserTurnFrame,
)
from voice_harness.core.state import CONTINUATION_STATES, State, TurnStateTracker
from voice_harness.core.stt import BYTES_PER_MS, STTClient, STTResult


@dataclass
class TurnParams:
    preroll_ms: int = 500  # audio kept from before VAD fired (covers start_secs)
    min_turn_audio_ms: int = 500  # shorter turns are dropped as "too_short"
    min_interim_ms: int = 500  # shorter segments get no interim transcript


class TurnProcessor(FrameProcessor):
    def __init__(
        self,
        *,
        tracker: TurnStateTracker,
        stt: STTClient,
        vad: VADAnalyzer,
        turn_analyzer: BaseTurnAnalyzer,
        params: TurnParams | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._tracker = tracker
        self._trace = tracker.trace
        self._stt = stt
        self._vad = vad
        self._smart_turn = turn_analyzer
        self._p = params or TurnParams()

        self._speaking = False  # VAD edge state
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._segment: bytearray | None = None
        self._turn_audio = bytearray()
        self._audio_turn = 0  # the turn _turn_audio belongs to
        self._flush_seq = 0  # bumped whenever an in-flight flush becomes stale
        self._flushing = False
        self._deferred_eot: str | None = None  # end of turn decided while a stale flush ran
        self._pending_barge: int | None = None  # turn whose reply was cut off
        self._seg_start = 0.0  # trace time the current speech segment began
        self._turn_start = 0.0  # ... and the current turn's first segment
        self._tasks: set[asyncio.Task] = set()

    # -- frame entry ----------------------------------------------------
    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        self._vad.set_sample_rate(setup.audio_in_sample_rate)
        self._smart_turn.set_sample_rate(setup.audio_in_sample_rate)
        self._smart_turn.update_vad_start_secs(self._vad.params.start_secs)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            await self._on_audio(frame.audio)
        elif isinstance(frame, (EndFrame, CancelFrame)):
            for task in list(self._tasks):
                task.cancel()
        await self.push_frame(frame, direction)

    # -- audio path -----------------------------------------------------
    async def _on_audio(self, audio: bytes) -> None:
        self._preroll.append(audio)
        self._preroll_bytes += len(audio)
        while self._preroll_bytes - len(self._preroll[0]) >= self._p.preroll_ms * BYTES_PER_MS:
            self._preroll_bytes -= len(self._preroll.popleft())
        if self._segment is not None:
            self._segment.extend(audio)

        vad_state = await self._vad.analyze_audio(audio)
        if not self._speaking and vad_state == VADState.SPEAKING:
            self._speaking = True
            self._segment = bytearray(b"".join(self._preroll))
            self._seg_start = self._trace.now() - self._vad.params.start_secs
            await self._on_vad_start()
        elif self._speaking and vad_state == VADState.QUIET:
            self._speaking = False
            await self._on_vad_stop()

        if self._smart_turn.append_audio(audio, self._speaking) == EndOfTurnState.COMPLETE:
            self._end_of_turn("smart_turn_timeout")

    async def _on_vad_start(self) -> None:
        t = self._tracker
        self._deferred_eot = None
        self._trace.emit("vad_start", state=t.state.value)
        state = t.state
        if state is State.IDLE:
            self._open_new_turn()
            self._turn_start = self._seg_start
            t.fire("vad_start")
        elif state is State.PROCESSING_STT:
            self._flush_seq += 1  # any flush in flight is now stale
            t.fire("vad_start")
        elif state in CONTINUATION_STATES:
            turn = t.turn
            if turn != self._audio_turn:
                # The agent started this turn itself (opening, unprompted speech):
                # the user's speech starts it afresh, not the previous turn's audio.
                self._turn_audio = bytearray()
                self._audio_turn = turn
                self._turn_start = self._seg_start
            self._flush_seq += 1
            self._trace.emit("continuation", reason="speech_before_reply_audio")
            t.fire("continuation")
            await self.push_frame(ContinuationFrame(turn_id=turn))
            # Drop any reply audio synthesized but not yet played.
            await self.broadcast_interruption()
        elif state is State.SPEAKING:
            cut = t.turn
            self._trace.emit("barge_in", interrupted_turn=cut)
            t.fire("barge_in")
            await self.push_frame(BargeInFrame(turn_id=cut))
            self._open_new_turn()
            self._turn_start = self._seg_start
            self._pending_barge = cut
            t.fire("user_speaking")
            await self.broadcast_interruption()

    def _open_new_turn(self) -> None:
        self._flush_seq += 1
        self._turn_audio = bytearray()
        self._audio_turn = self._tracker.new_turn()
        self._tracker.mark("turn_start")

    async def _on_vad_stop(self) -> None:
        segment = bytes(self._segment or b"")
        self._segment = None
        self._turn_audio.extend(segment)
        seg_ms = len(segment) // BYTES_PER_MS
        self._trace.emit("vad_stop", segment_ms=seg_ms, turn_audio_ms=len(self._turn_audio) // BYTES_PER_MS)
        self._tracker.mark("last_vad_stop")
        self._tracker.fire("vad_stop")

        if seg_ms >= self._p.min_interim_ms:
            self._spawn(self._interim(segment, self._tracker.turn, self._seg_start), "interim")

        state, metrics = await self._smart_turn.analyze_end_of_turn()
        complete = state == EndOfTurnState.COMPLETE
        self._trace.emit(
            "smart_turn",
            complete=complete,
            prob=_round(getattr(metrics, "probability", None), 3),
            infer_ms=_round(getattr(metrics, "inference_time_ms", None), 1),
        )
        if complete:
            self._end_of_turn("smart_turn")

    # -- end of turn: whole-turn transcription ---------------------------
    def _end_of_turn(self, reason: str) -> None:
        if self._tracker.state is not State.PROCESSING_STT:
            return
        if self._flushing:
            self._deferred_eot = reason
            return
        self._flush_seq += 1
        self._trace.emit(
            "turn_end",
            reason=reason,
            smart_turn_wait_ms=self._tracker.since("last_vad_stop"),
            turn_audio_ms=len(self._turn_audio) // BYTES_PER_MS,
        )
        self._spawn(
            self._flush(self._flush_seq, self._tracker.turn, bytes(self._turn_audio), self._turn_start), "flush"
        )

    async def _flush(self, seq: int, turn: int, audio: bytes, started: float = 0.0) -> None:
        self._flushing = True
        try:
            audio_ms = len(audio) // BYTES_PER_MS
            if audio_ms < self._p.min_turn_audio_ms:
                result = STTResult("", 0.0, audio_ms, filtered="too_short")
            else:
                result = self._echo_check(await self._stt.transcribe(audio), started)
        finally:
            self._flushing = False
        stale = seq != self._flush_seq
        self._trace.emit(
            "stt_final",
            turn=turn,
            text=result.text,
            ms=result.ms,
            audio_ms=result.audio_ms,
            filtered=result.filtered,
            stale=stale or None,
        )
        if stale:
            # The user resumed speaking; a later end of turn re-transcribes
            # everything. If that end of turn was already decided while this
            # flush ran, act on it now.
            if self._deferred_eot is not None:
                reason, self._deferred_eot = self._deferred_eot, None
                self._end_of_turn(reason)
            return

        if result.usable:
            await self._resolve_barge(confirmed=True)
            self._tracker.mark("turn_sent")
            self._tracker.fire("user_turn", text=result.text)
            await self._client({"type": "transcript", "text": result.text, "turn": turn})
            await self.push_frame(UserTurnFrame(turn_id=turn, text=result.text))
        else:
            await self._resolve_barge(confirmed=False)
            self._turn_audio = bytearray()
            self._tracker.fire("empty_turn", reason=result.filtered)
            await self._client({"type": "turn_empty", "reason": result.filtered, "turn": turn})

    async def _interim(self, segment: bytes, turn: int, started: float = 0.0) -> None:
        result = self._echo_check(await self._stt.transcribe(segment), started)
        # A segment transcribed after its turn was superseded must not touch
        # the current turn (Muse bug: late interims leaked into the next turn
        # and could falsely confirm a held-back interruption).
        stale = turn != self._tracker.turn
        self._trace.emit(
            "stt_interim",
            turn=turn,
            text=result.text,
            ms=result.ms,
            audio_ms=result.audio_ms,
            filtered=result.filtered,
            stale=stale or None,
        )
        if stale or not result.usable:
            return
        await self._resolve_barge(confirmed=True)
        await self._client({"type": "transcript", "text": result.text, "interim": True, "turn": turn})

    async def _resolve_barge(self, *, confirmed: bool) -> None:
        if self._pending_barge is None:
            return
        cut, self._pending_barge = self._pending_barge, None
        self._trace.emit("interruption_confirmed" if confirmed else "interruption_discarded", interrupted_turn=cut)
        await self.push_frame(InterruptionResolvedFrame(turn_id=cut, confirmed=confirmed))

    def _echo_check(self, result: STTResult, started: float) -> STTResult:
        """Our own recent speech picked up by the mic is not a turn (core/echo.py)."""
        if result.usable and self._tracker.echo.is_echo(result.text, started):
            return replace(result, filtered="echo")
        return result

    # -- helpers ----------------------------------------------------------
    async def _client(self, message: dict) -> None:
        await self.push_frame(OutputTransportMessageUrgentFrame(message=message))

    def _spawn(self, coro, name: str) -> None:
        task = self.create_task(coro, name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


def _round(v: float | None, n: int) -> float | None:
    return None if v is None else round(float(v), n)
