"""Watches what reaches the audio output and drives SPEAKING / IDLE.

Sits between TTS and the output transport. Downstream it sees the TTS audio and
text; upstream it sees the output's BotStarted/StoppedSpeaking frames, which
mark when audio actually plays (the end of the continuation window).
"""

from __future__ import annotations

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_harness.core.frames import SegmentEndFrame, SegmentStartFrame
from voice_harness.core.state import CONTINUATION_STATES, State, TurnStateTracker


class PlaybackObserver(FrameProcessor):
    def __init__(self, *, tracker: TurnStateTracker, **kwargs):
        super().__init__(**kwargs)
        self._tracker = tracker
        self._trace = tracker.trace
        self._bot_speaking = False
        self._audio_this_reply = 0
        self._reply_end_seen = False
        # What was heard of the current reply, for barge-in. Pipecat emits each
        # sentence's TTSTextFrame right after that sentence's audio, so a
        # sentence starts at the audio total seen before its audio frames.
        self._reply_turn = 0
        self._chunks: list[tuple[float, str]] = []  # (start offset s, text)
        self._text_offset = 0.0
        self._played_s = 0.0  # completed speaking intervals this reply
        self._speaking_since: float | None = None
        self._audio_s = 0.0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        t = self._tracker
        if isinstance(frame, (SegmentStartFrame, SegmentEndFrame)):
            pass  # a voice switch inside one reply: the reply carries on
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._reset_reply()
            self._reply_turn = t.turn
            t.echo.new_reply()
        elif isinstance(frame, TTSAudioRawFrame):
            self._audio_this_reply += len(frame.audio)
            self._audio_s += len(frame.audio) / 2 / frame.sample_rate
        elif isinstance(frame, TTSTextFrame) and direction == FrameDirection.DOWNSTREAM:
            self._chunks.append((self._text_offset, frame.text))
            t.echo.sentence(self._text_offset, frame.text)
            self._trace.emit("tts_text", text=frame.text, at_s=round(self._text_offset, 2))
            self._text_offset = self._audio_s
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._reply_end_seen = True
            if self._audio_this_reply == 0 and t.state in CONTINUATION_STATES:
                t.fire("reply_silent")
            else:
                self._maybe_done()
        elif isinstance(frame, BotStartedSpeakingFrame) and direction == FrameDirection.UPSTREAM:
            self._bot_speaking = True
            self._speaking_since = self._trace.now()
            t.echo.playing(self._speaking_since, self._played_s)
            self._trace.emit("bot_started")
            if t.state in CONTINUATION_STATES:
                t.fire("bot_started")
        elif isinstance(frame, BotStoppedSpeakingFrame) and direction == FrameDirection.UPSTREAM:
            self._bot_speaking = False
            if self._speaking_since is not None:
                self._played_s += self._trace.now() - self._speaking_since
                self._speaking_since = None
            t.echo.stopped(self._trace.now())
            self._trace.emit("bot_stopped")
            self._maybe_done()
        elif isinstance(frame, InterruptionFrame) and direction == FrameDirection.DOWNSTREAM:
            self._record_heard()
            self._reset_reply()
        await self.push_frame(frame, direction)

    def _record_heard(self) -> None:
        played = self._played_s
        if self._speaking_since is not None:
            played += self._trace.now() - self._speaking_since
        if played <= 0 or not self._reply_turn:
            return
        heard = [text for start, text in self._chunks if start < played]
        self._tracker.heard[self._reply_turn] = [f"{x} " for x in heard]
        self._trace.emit("heard", turn=self._reply_turn, played_s=round(played, 2), sentences=len(heard))

    def _reset_reply(self) -> None:
        self._audio_this_reply = 0
        self._audio_s = 0.0
        self._reply_end_seen = False
        self._chunks = []
        self._text_offset = 0.0
        self._played_s = 0.0
        self._speaking_since = None

    def _maybe_done(self) -> None:
        t = self._tracker
        if (
            t.state is State.SPEAKING
            and not self._bot_speaking
            and self._reply_end_seen
            and t.turn in t.reply_finished
        ):
            t.fire("reply_done")
