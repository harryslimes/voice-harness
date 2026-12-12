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
from dataclasses import dataclass, fields, replace

from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, EndOfTurnState
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADState
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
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

MANUAL_MAX_MS = 120_000  # push to talk: uncommitted audio kept at most


@dataclass
class TurnParams:
    preroll_ms: int = 500  # audio kept from before VAD fired (covers start_secs)
    min_turn_audio_ms: int = 500  # shorter turns are dropped as "too_short"
    min_interim_ms: int = 500  # shorter segments get no interim transcript
    # Live partials: while the user is speaking, re-transcribe the turn so far every
    # partial_ms of new audio (0 = off). At most one in flight; a tick that comes
    # while one is still running is skipped. Traced as "stt_partial".
    partial_ms: int = 0
    # Turn patience (None = the analyzers' own behaviour, the live page's "snappy").
    # Silences are total silence after speech ends.
    min_silence_ms: int | None = None  # a turn may not end sooner (>= the VAD's stop_secs)
    max_silence_ms: int | None = None  # ... and ends regardless after this much silence
    end_confidence: float | None = None  # Smart Turn probability needed to end at a pause
    manual: bool = False  # push to talk: turns end only on commit() (turn_detection: none)
    # A turn that starts while our audio is playing (or just after) with less actual
    # speech than this is the speaker leaking into the mic, a cough or a bump, not a
    # turn ("Rick already has": ~180 ms). A real "no"/"stop" is 250-400 ms.
    min_speech_near_playback_ms: int = 250
    # The client cancels echo itself (?aec=client): don't judge turns by similarity to
    # the reply or by being short near playback; drop only near-verbatim runs of 6+
    # words of the reply that was playing (EchoGuard.exact_echo), traced as echo_dropped.
    aec_client: bool = False
    # When Smart Turn is sure the user is mid-sentence (probability below
    # incomplete_below), wait up to this much silence instead of max_silence_ms
    # (None = no difference). For thinking pauses in long turns.
    max_silence_incomplete_ms: int | None = None
    incomplete_below: float = 0.1
    # Speech detection (None = the server's VADParams). min_volume: sound quieter than
    # this (0-1, Pipecat's loudness scale) is never speech; vad_confidence: how sure
    # Silero must be; start_ms: how long speech must last before a turn or barge-in starts.
    min_volume: float | None = None
    vad_confidence: float | None = None
    start_ms: int | None = None
    # min_volume while our reply is playing at the client (or just stopped; None = same as
    # min_volume). A client echo canceller that hasn't converged leaves the reply in the mic
    # at speech-like loudness; a barge-in then has to be as loud as normal speech.
    playback_min_volume: float | None = None


# Named levels. snappy = today's defaults (VAD stop 0.2 s, Smart Turn 0.5, timeout 0.2 + 1.0 s).
PATIENCE: dict[str, dict] = {
    "snappy": {"min_silence_ms": 200, "end_confidence": 0.5, "max_silence_ms": 1200},
    "normal": {"min_silence_ms": 500, "end_confidence": 0.65, "max_silence_ms": 2000},
    "patient": {"min_silence_ms": 900, "end_confidence": 0.8, "max_silence_ms": 3500},
}
LIMITS = {"min_silence_ms": (200, 5000), "max_silence_ms": (200, 10000), "end_confidence": (0.05, 0.99),
          "max_silence_incomplete_ms": (200, 20000), "min_volume": (0.0, 1.0), "vad_confidence": (0.1, 0.95),
          "start_ms": (60, 1000), "playback_min_volume": (0.0, 1.0)}
FLOATS = {"end_confidence", "min_volume", "vad_confidence", "playback_min_volume"}
# A client with its own echo canceller (?aec=client) can afford to hear quieter speech,
# and gets the longer wait for clearly unfinished sentences, unless it says otherwise.
# Quiet speech counts only while nothing of ours is playing: leftover echo from a canceller
# that hasn't settled measured 0.43-0.77 on this scale (real speech ~0.7-0.9).
AEC_CLIENT_DEFAULTS = {"min_volume": 0.4, "max_silence_incomplete_ms": 8000, "playback_min_volume": 0.6}
SETTING_KEYS = ("patience", *LIMITS)


def turn_settings(base: TurnParams, settings: dict) -> TurnParams:
    """Apply {"patience", "min_silence_ms", "max_silence_ms", "end_confidence", "manual"}
    (any subset; a level first, explicit values on top) to ``base``, clamped to LIMITS."""
    out: dict = {}
    level = settings.get("patience")
    if level is not None:
        if level not in PATIENCE:
            raise ValueError(f"patience must be one of {', '.join(PATIENCE)}")
        out.update(PATIENCE[level])
    for key, (lo, hi) in LIMITS.items():
        v = settings.get(key)
        if v is None:
            continue
        v = float(v)
        out[key] = min(max(v, lo), hi) if key in FLOATS else int(min(max(v, lo), hi))
    aec = settings.get("aec")
    if aec is not None:
        if aec not in ("client", "none"):
            raise ValueError("aec must be client or none")
        out["aec_client"] = aec == "client"
        if aec == "client":
            for key, v in AEC_CLIENT_DEFAULTS.items():
                if settings.get(key) is None:
                    out[key] = v
    if "manual" in settings and settings["manual"] is not None:
        out["manual"] = bool(settings["manual"])
    p = replace(base, **out)
    if p.min_silence_ms is not None and p.max_silence_ms is not None and p.max_silence_ms < p.min_silence_ms:
        p = replace(p, max_silence_ms=p.min_silence_ms)
    return p


def describe(p: TurnParams) -> dict:
    """The patience fields of ``p`` (for session.updated / traces)."""
    return {f.name: getattr(p, f.name) for f in fields(p)
            if f.name in (*LIMITS, "manual")}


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
        self._quiet_ms = 0.0  # silence since the last vad_stop
        self._end_pending: str | None = None  # turn judged over; waiting for min_silence_ms
        self._timed_out = False  # max_silence_ms already fired for this silence
        self._manual_buf = bytearray()  # push to talk: everything since the last commit/clear
        self._committed = False  # push to talk: this turn was committed, its flush is running
        self._partial_busy = False
        self._since_partial = 0  # bytes of speech since the last partial started
        self._seg_start = 0.0  # trace time the current speech segment began
        self._seg_pre = 0  # bytes of pre-roll at the start of the current segment
        self._turn_speech_ms = 0.0  # speech (not pre-roll/trailing silence) in this turn
        self._turn_near = False  # this turn began while our audio was (just) playing
        self._vad_playback = False  # VAD currently uses playback_min_volume
        self._turn_start = 0.0  # ... and the current turn's first segment
        self._last_prob: float | None = None  # Smart Turn's probability at the last pause
        self._tasks: set[asyncio.Task] = set()

    # -- frame entry ----------------------------------------------------
    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        self._vad.set_sample_rate(setup.audio_in_sample_rate)
        self._smart_turn.set_sample_rate(setup.audio_in_sample_rate)
        self._vad_base = self._vad.params
        self._apply_vad()
        # We time the end-of-turn silence ourselves (TurnParams.max_silence_ms): the
        # analyzer's own timer stops counting once its model says "complete", which a
        # stricter end_confidence may overrule.
        self._analyzer_stop_ms = float(getattr(self._smart_turn, "_stop_ms", 1000.0))
        if hasattr(self._smart_turn, "_stop_ms"):
            self._smart_turn._stop_ms = 1e12

    @property
    def params(self) -> TurnParams:
        return self._p

    def apply_settings(self, settings: dict) -> TurnParams:
        """Change patience / push-to-talk mid-session (Realtime session.update)."""
        was_manual = self._p.manual
        self._p = turn_settings(self._p, settings)
        if was_manual and not self._p.manual:
            # back to automatic turns: an open, uncommitted turn keeps what was said so far
            if self._tracker.state in (State.LISTENING, State.PROCESSING_STT) and not self._committed:
                self._turn_audio.extend(self._manual_buf)
            self._manual_buf = bytearray()
        self._apply_vad()
        self._trace.emit("turn_settings", **describe(self._p))
        return self._p

    def _apply_vad(self) -> None:
        """Speech detection settings for this connection, over the server's VADParams."""
        base = getattr(self, "_vad_base", None)
        if base is None:
            return  # before setup(): applied there
        p = self._p
        min_volume = p.min_volume
        if self._vad_playback and p.playback_min_volume is not None:
            min_volume = p.playback_min_volume
        params = base.model_copy(update={k: v for k, v in {
            "min_volume": min_volume, "confidence": p.vad_confidence,
            "start_secs": None if p.start_ms is None else p.start_ms / 1000}.items() if v is not None})
        if params != self._vad.params:
            self._vad.set_params(params)
        self._smart_turn.update_vad_start_secs(params.start_secs)

    def _vad_stop_ms(self) -> float:
        return self._vad.params.stop_secs * 1000

    def _min_silence(self) -> float:
        return self._p.min_silence_ms if self._p.min_silence_ms is not None else self._vad_stop_ms()

    def _max_silence(self) -> float:
        p = self._p
        if (p.max_silence_incomplete_ms is not None and self._last_prob is not None
                and self._last_prob < p.incomplete_below):
            return max(p.max_silence_incomplete_ms, p.max_silence_ms or 0)
        if self._p.max_silence_ms is not None:
            return self._p.max_silence_ms
        return self._vad_stop_ms() + self._analyzer_stop_ms

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            await self._on_audio(frame.audio)
        elif isinstance(frame, InputTransportMessageFrame) and isinstance(frame.message, dict):
            await self._on_client_message(frame.message)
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
        if self._p.manual:
            self._manual_buf.extend(audio)
            if len(self._manual_buf) > MANUAL_MAX_MS * BYTES_PER_MS:
                del self._manual_buf[: len(self._manual_buf) - MANUAL_MAX_MS * BYTES_PER_MS]
        if self._segment is not None:
            self._maybe_partial(len(audio))

        if not self._speaking and self._p.playback_min_volume is not None:
            playing = self._tracker.echo.near_playback(self._trace.now())
            if playing != self._vad_playback:  # switch only between speech segments
                self._vad_playback = playing
                self._apply_vad()
        vad_state = await self._vad.analyze_audio(audio)
        if not self._speaking and vad_state == VADState.SPEAKING:
            self._speaking = True
            self._segment = bytearray(b"".join(self._preroll))
            self._seg_pre = len(self._segment)
            self._seg_start = self._trace.now() - self._vad.params.start_secs
            await self._on_vad_start()
        elif self._speaking and vad_state == VADState.QUIET:
            self._speaking = False
            await self._on_vad_stop()

        self._smart_turn.append_audio(audio, self._speaking)  # its buffer; its timeout is ours (setup)
        if self._speaking or self._p.manual:
            return
        self._quiet_ms += len(audio) / BYTES_PER_MS
        silence = self._vad_stop_ms() + self._quiet_ms
        if self._end_pending is not None and silence >= self._min_silence():
            reason, self._end_pending = self._end_pending, None
            self._end_of_turn(reason)
        elif (not self._timed_out and self._tracker.state is State.PROCESSING_STT
              and silence >= self._max_silence()):
            self._timed_out = True
            self._end_pending = None
            self._end_of_turn("smart_turn_timeout")

    async def _on_vad_start(self) -> None:
        t = self._tracker
        self._deferred_eot = None
        self._end_pending = None
        self._timed_out = False
        self._quiet_ms = 0.0
        self._last_prob = None
        self._trace.emit("vad_start", state=t.state.value)
        state = t.state
        if self._p.manual and self._committed and state is State.PROCESSING_STT:
            return  # push to talk: the committed turn is being transcribed; this is the next one's audio
        if state is State.IDLE:
            self._open_new_turn()
            self._turn_start = self._seg_start
            self._turn_near = t.echo.near_playback(self._seg_start)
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
                self._turn_speech_ms = 0.0
                self._turn_near = t.echo.near_playback(self._seg_start)
            self._flush_seq += 1
            self._trace.emit("continuation", reason="speech_before_reply_audio")
            t.fire("continuation")
            await self.push_frame(ContinuationFrame(turn_id=turn))
            # Drop any reply audio synthesized but not yet played.
            await self.broadcast_interruption()
        elif state is State.SPEAKING:
            if self._p.manual:
                self._manual_buf = bytearray(self._segment or b"")  # the new turn starts here
            cut = t.turn
            self._trace.emit("barge_in", interrupted_turn=cut)
            t.fire("barge_in")
            await self.push_frame(BargeInFrame(turn_id=cut))
            self._open_new_turn()
            self._turn_start = self._seg_start
            self._turn_near = True
            self._pending_barge = cut
            t.fire("user_speaking")
            await self.broadcast_interruption()

    def _maybe_partial(self, nbytes: int) -> None:
        if not self._p.partial_ms or not self._speaking:
            return
        self._since_partial += nbytes
        if self._since_partial < self._p.partial_ms * BYTES_PER_MS or self._partial_busy:
            return
        self._since_partial = 0
        self._partial_busy = True
        live = self._manual_buf if self._p.manual else (self._segment or b"")
        audio = bytes(self._turn_audio) + bytes(live)
        self._spawn(self._partial(audio, self._tracker.turn, self._turn_start), "partial")

    # -- push to talk (manual turns) ---------------------------------------
    async def _on_client_message(self, msg: dict) -> None:
        kind = msg.get("type")
        if isinstance(msg.get("turn_settings"), dict):  # Realtime session.update (any message type)
            self.apply_settings(msg["turn_settings"])
        if kind == "turn_commit" and self._p.manual:
            self.commit()
        elif kind == "turn_clear" and self._p.manual:
            self.clear()

    def commit(self) -> bool:
        """End the user's turn now (input_audio_buffer.commit). False if there was nothing to commit."""
        t = self._tracker
        audio_ms = (len(self._turn_audio) + len(self._manual_buf)) // BYTES_PER_MS
        if t.state not in (State.IDLE, State.LISTENING, State.PROCESSING_STT) or self._committed or not audio_ms:
            self._trace.emit("commit_ignored", state=t.state.value,
                             reason="empty" if not audio_ms else "no_open_turn")
            return False
        if t.state is State.IDLE:
            self._open_new_turn()
            self._turn_start = self._trace.now() - len(self._manual_buf) / BYTES_PER_MS / 1000
        self._turn_audio.extend(self._manual_buf)
        self._manual_buf = bytearray()
        t.fire("commit")
        self._committed = True
        self._end_of_turn("commit")
        return True

    def clear(self) -> None:
        """Drop the uncommitted audio (input_audio_buffer.clear); an open turn is abandoned."""
        self._manual_buf = bytearray()
        t = self._tracker
        if t.state in (State.LISTENING, State.PROCESSING_STT) and not self._committed:
            self._flush_seq += 1
            self._turn_audio = bytearray()
            t.fire("cleared")
        self._trace.emit("turn_cleared")

    async def _partial(self, audio: bytes, turn: int, started: float) -> None:
        try:
            result = self._echo_check(await self._stt.transcribe(audio), started)
        finally:
            self._partial_busy = False
        # A slow transcription can land just after a pause began (PROCESSING_STT, same
        # turn, not yet ended): still worth sending, or the live line freezes until
        # speech resumes.
        state = self._tracker.state
        paused = state is State.PROCESSING_STT and not self._flushing and self._deferred_eot is None
        if turn != self._tracker.turn or not result.usable or not (state is State.LISTENING or paused):
            return  # superseded, empty/filler/echo, or the turn already ended
        self._trace.emit("stt_partial", turn=turn, text=result.text, ms=result.ms, audio_ms=result.audio_ms)

    def _open_new_turn(self) -> None:
        self._since_partial = 0
        self._flush_seq += 1
        self._turn_audio = bytearray()
        self._audio_turn = self._tracker.new_turn()
        self._turn_speech_ms = 0.0
        self._tracker.mark("turn_start")

    async def _on_vad_stop(self) -> None:
        segment = bytes(self._segment or b"")
        self._segment = None
        self._quiet_ms = 0.0
        manual = self._p.manual
        if not manual:
            self._turn_audio.extend(segment)
        seg_ms = len(segment) // BYTES_PER_MS
        # VAD fires start_secs into speech (covered by the pre-roll) and stop_secs into silence
        vp = self._vad.params
        speech_ms = max(0.0, (len(segment) - self._seg_pre) / BYTES_PER_MS + (vp.start_secs - vp.stop_secs) * 1000)
        self._turn_speech_ms += speech_ms
        self._trace.emit("vad_stop", segment_ms=seg_ms, turn_audio_ms=len(self._turn_audio) // BYTES_PER_MS,
                         speech_ms=round(speech_ms))
        if manual and self._tracker.state is not State.LISTENING:
            return  # push to talk, after a commit or during a reply: no turn bookkeeping
        self._tracker.mark("last_vad_stop")
        self._tracker.fire("vad_stop")

        if seg_ms >= self._p.min_interim_ms and not self._short_near_playback(speech_ms):
            self._spawn(self._interim(segment, self._tracker.turn, self._seg_start), "interim")
        if manual:
            return  # push to talk: the client ends the turn (commit)

        state, metrics = await self._smart_turn.analyze_end_of_turn()
        prob = getattr(metrics, "probability", None)
        self._last_prob = prob
        if self._p.end_confidence is not None and prob is not None:
            complete = prob >= self._p.end_confidence
        else:
            complete = state == EndOfTurnState.COMPLETE
        self._trace.emit(
            "smart_turn",
            complete=complete,
            prob=_round(prob, 3),
            infer_ms=_round(getattr(metrics, "inference_time_ms", None), 1),
        )
        if not complete:
            return
        if self._min_silence() > self._vad_stop_ms():
            self._end_pending = "smart_turn"  # _on_audio ends it once the silence is long enough
        else:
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
            elif self._short_near_playback(self._turn_speech_ms):
                result = STTResult("", 0.0, audio_ms, filtered="short_near_playback")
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

        self._committed = False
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

    def _short_near_playback(self, speech_ms: float) -> bool:
        return (not self._p.manual and not self._p.aec_client and self._turn_near
                and speech_ms < self._p.min_speech_near_playback_ms)

    def _echo_check(self, result: STTResult, started: float) -> STTResult:
        """Our own recent speech picked up by the mic is not a turn (core/echo.py)."""
        if not result.usable:
            return result
        echo = self._tracker.echo
        if self._p.aec_client:
            match = echo.exact_echo(result.text, started)
            if match is None:
                return result
            self._trace.emit("echo_dropped", text=result.text, matched=match, aec="client")
            return replace(result, filtered="echo")
        if echo.is_echo(result.text, started):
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
