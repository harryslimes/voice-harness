"""Hermetic stand-ins for the models, plus a session runner.

Audio convention: speech is a 220 Hz tone, silence is zeros. ``BurstSTT``
"transcribes" by counting tone bursts and naming them one, two, three... so a
whole-turn transcript shows exactly which segments it covered.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import numpy as np
from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, BaseTurnParams, EndOfTurnState
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams

from voice_harness.bridges.fake import FakeAgent
from voice_harness.core.pipeline import Components
from voice_harness.core.stt import STTResult, classify
from voice_harness.debug.replay import Session as _Session
from voice_harness.debug.replay import SilentTTS
from voice_harness.debug.replay import run_session as _run_session
from voice_harness.debug.trace import Trace

RATE = 16000
WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def tone(seconds: float, amp: float = 0.3) -> bytes:
    t = np.arange(int(RATE * seconds)) / RATE
    return (np.sin(2 * np.pi * 220 * t) * amp * 32767).astype(np.int16).tobytes()


def bursts(pcm16: bytes, min_ms: int = 400) -> list[int]:
    """Durations (ms) of tone bursts at least ``min_ms`` long."""
    x = np.abs(np.frombuffer(pcm16, dtype=np.int16).astype(np.float32))
    frame = RATE // 100  # 10 ms
    n = len(x) // frame
    active = [x[i * frame : (i + 1) * frame].mean() > 500 for i in range(n)]
    out, run = [], 0
    for a in [*active, False]:
        if a:
            run += 1
        elif run:
            if run * 10 >= min_ms:
                out.append(run * 10)
            run = 0
    return out


class EnergyVAD(VADAnalyzer):
    def __init__(self, params: VADParams | None = None):
        super().__init__(
            sample_rate=RATE,
            params=params or VADParams(confidence=0.5, start_secs=0.2, stop_secs=0.2, min_volume=0.0),
        )

    def num_frames_required(self) -> int:
        return RATE // 50  # 20 ms

    def voice_confidence(self, buffer: bytes) -> float:
        x = np.frombuffer(buffer, dtype=np.int16).astype(np.float32)
        return 1.0 if np.abs(x).mean() > 500 else 0.0


class ScriptedSmartTurn(BaseTurnAnalyzer):
    """Answers analyze_end_of_turn from ``script`` (then COMPLETE); silence
    longer than ``stop_secs`` completes the turn like the real analyzer."""

    def __init__(self, script: list[bool] | None = None, stop_secs: float = 1.0):
        super().__init__(sample_rate=RATE)
        self.script = list(script or [])
        self._params = BaseTurnParams()
        self._stop_ms = stop_secs * 1000
        self._silence_ms = 0.0
        self._triggered = False

    @property
    def speech_triggered(self) -> bool:
        return self._triggered

    @property
    def params(self) -> BaseTurnParams:
        return self._params

    def append_audio(self, buffer: bytes, is_speech: bool) -> EndOfTurnState:
        if is_speech:
            self._triggered, self._silence_ms = True, 0.0
        elif self._triggered:
            self._silence_ms += len(buffer) / 2 / RATE * 1000
            if self._silence_ms >= self._stop_ms:
                self.clear()
                return EndOfTurnState.COMPLETE
        return EndOfTurnState.INCOMPLETE

    async def analyze_end_of_turn(self):
        complete = self.script.pop(0) if self.script else True
        if complete:
            self.clear()
        return (EndOfTurnState.COMPLETE if complete else EndOfTurnState.INCOMPLETE), None

    def clear(self):
        self._triggered, self._silence_ms = False, 0.0


@dataclass
class BurstSTT:
    """Names each >=400 ms burst; shorter noise transcribes as empty.

    ``delay(audio_ms, call_index) -> seconds`` simulates request latency.
    """

    delay: Callable[[int, int], float] = lambda audio_ms, n: 0.05
    calls: list[int] = field(default_factory=list)

    async def transcribe(self, pcm16: bytes) -> STTResult:
        audio_ms = len(pcm16) // 32
        n = len(self.calls)
        self.calls.append(audio_ms)
        await asyncio.sleep(self.delay(audio_ms, n))
        text = " ".join(WORDS[: len(bursts(pcm16))])
        return STTResult(text, 1.0, audio_ms, filtered=classify(text))

    async def close(self) -> None:
        pass


class Session(_Session):
    """Session plus tone helpers and quick access to the fake STT/TTS."""

    @property
    def stt(self) -> BurstSTT:
        return self.components.stt

    @property
    def tts(self) -> SilentTTS:
        return self.components.tts

    async def say(self, seconds: float) -> None:
        await self.feed.feed(tone(seconds))

    async def noise(self, seconds: float = 0.3) -> None:
        await self.feed.feed(tone(seconds))


async def run_session(
    script: Callable[[Session], Awaitable[None]],
    *,
    agent: FakeAgent | None = None,
    stt: BurstSTT | None = None,
    smart_turn: ScriptedSmartTurn | None = None,
    tts: SilentTTS | None = None,
    trace_path=None,
    turn_params=None,
) -> Session:
    components = Components(
        stt=stt or BurstSTT(),
        tts=tts or SilentTTS(),
        vad=EnergyVAD(),
        turn_analyzer=smart_turn or ScriptedSmartTurn(),
    )

    return await _run_session(
        script, components=components, agent=agent, trace=Trace(trace_path), session_cls=Session,
        turn_params=turn_params,
    )
