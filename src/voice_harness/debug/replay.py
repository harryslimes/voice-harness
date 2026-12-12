"""Replay harness: feed recorded audio through the real pipeline and check the trace.

A fixture is a JSON spec next to a 16 kHz mono PCM16 WAV:

    {
      "wav": "barge_in.wav",
      "agent": {"replies": ["...", "..."], "first_delay": 0.3},
      "expect": {
        "transitions": [["IDLE", "LISTENING", "vad_start"], ...],
        "sends": [[1, "tell me a story"], ...],        # normalised text
        "events": {"barge_in": 1, "continuation": 0}  # event counts
      }
    }

The WAV is fed at real-time pace through the real Silero VAD, SmartTurn and
Parakeet STT, with a scripted FakeAgent, a silent deterministic TTS and the
null audio output (Pipecat's real output transport timing). After the WAV, the
harness keeps feeding silence until the session is idle again.

    uv run python -m voice_harness.debug.replay tests/fixtures/replay/barge_in.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import wave
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pipecat.frames.frames import Frame
from pipecat.pipeline.task import PipelineParams
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.workers.runner import WorkerRunner

from voice_harness.bridges.fake import FakeAgent
from voice_harness.core.frames import VoiceSwitchFrame
from voice_harness.core.pipeline import Components, VoiceConfig, build_pipeline
from voice_harness.core.speech import SKIP_TEXT_TYPES, TTS_TEXT_TRANSFORMS
from voice_harness.core.state import State, TurnStateTracker
from voice_harness.core.stt_models import SwitchableSTT
from voice_harness.core.turn import TurnParams
from voice_harness.core.turn_analyzer import make_smart_turn
from voice_harness.debug.trace import Trace
from voice_harness.debug.virtual import AudioFeedInput, NullAudioOutput


class SilentTTS(TTSService):
    """Deterministic TTS: ``seconds_per_char`` of silence per character."""

    def __init__(self, seconds_per_char: float = 0.04, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=TTSSettings(model="silent", voice="none", language=None),
            skip_text_types=SKIP_TEXT_TYPES,
            text_transforms=TTS_TEXT_TRANSFORMS,
            **kwargs,
        )
        self._spc = seconds_per_char
        self.spoken: list[str] = []
        self.voice = "none"
        self.spoken_as: list[tuple[str, str]] = []  # (voice, text)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, VoiceSwitchFrame):  # as HttpTTSService does
            self.voice = frame.voice
            return
        await super().process_frame(frame, direction)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        self.spoken.append(text)
        self.spoken_as.append((self.voice, text))
        pcm = b"\x00\x00" * int(24000 * self._spc * len(text))

        async def body():
            yield pcm

        async for frame in self._stream_audio_frames_from_iterator(
            body(), in_sample_rate=24000, context_id=context_id
        ):
            yield frame


@dataclass
class Session:
    trace: Trace
    tracker: TurnStateTracker
    agent: FakeAgent
    components: Components
    feed: AudioFeedInput

    async def play(self, pcm16: bytes) -> None:
        await self.feed.feed(pcm16)

    async def pause(self, seconds: float) -> None:
        await self.feed.silence(seconds)

    async def until(self, pred: Callable[[], bool], timeout: float = 10.0) -> None:
        """Feed silence until ``pred()`` holds."""
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while not pred():
            if loop.time() > end:
                tail = self.trace.events[-5:]
                raise AssertionError(f"timed out; state={self.tracker.state} tail={tail}")
            await self.feed.silence(0.04)

    async def until_state(self, state: State, timeout: float = 10.0) -> None:
        await self.until(lambda: self.tracker.state is state, timeout)

    async def until_settled(self, timeout: float = 30.0, quiet: float = 1.0) -> None:
        """Feed silence until IDLE and nothing has been traced for ``quiet`` s."""
        await self.until(
            lambda: self.tracker.state is State.IDLE
            and self.trace.now() - self.trace.events[-1]["t"] >= quiet,
            timeout,
        )


async def run_session(
    script: Callable[[Session], Awaitable[None]],
    *,
    components: Components,
    agent: FakeAgent | None = None,
    trace: Trace | None = None,
    turn_params: TurnParams | None = None,
    session_cls: type[Session] = Session,
) -> Session:
    trace = trace or Trace()
    tracker = TurnStateTracker(trace)
    agent = agent or FakeAgent()
    feed = AudioFeedInput()
    pipeline = build_pipeline(
        transport_in=feed,
        transport_out=NullAudioOutput(),
        bridge=agent,
        tracker=tracker,
        components=components,
        turn_params=turn_params,
    )
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
        enable_rtvi=False,
        cancel_on_idle_timeout=False,
        idle_timeout_secs=None,
    )
    session = session_cls(trace, tracker, agent, components, feed)

    async def drive():
        try:
            await script(session)
        finally:
            await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), drive())
    trace.close()
    return session


# -- fixtures -------------------------------------------------------------


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{path}: need 16 kHz mono PCM16")
        return w.readframes(w.getnframes())


@dataclass
class Fixture:
    path: Path
    spec: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> Fixture:
        p = Path(path)
        return cls(p, json.loads(p.read_text()))

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def audio(self) -> bytes:
        return read_wav(self.path.parent / self.spec["wav"])

    def agent(self) -> FakeAgent:
        cfg = dict(self.spec.get("agent", {}))
        replies = list(cfg.pop("replies", []))

        def reply(text: str) -> str:
            return replies.pop(0) if replies else "Okay."

        return FakeAgent(reply=reply, **cfg)


@dataclass
class ReplayResult:
    fixture: Fixture
    trace: Trace
    agent: FakeAgent
    failures: list[str] = field(default_factory=list)

    @property
    def sends(self) -> list[list]:
        return [[c[1], norm(c[2])] for c in self.agent.calls if c[0] == "send"]

    def check(self) -> list[str]:
        exp = self.fixture.spec.get("expect", {})
        f: list[str] = []
        got = [list(t) for t in self.trace.transitions()]
        if "transitions" in exp and got != exp["transitions"]:
            f.append(f"transitions:\n  want {exp['transitions']}\n  got  {got}")
        if "sends" in exp and self.sends != exp["sends"]:
            f.append(f"sends: want {exp['sends']} got {self.sends}")
        for ev, n in exp.get("events", {}).items():
            if (k := len(self.trace.of(ev))) != n:
                f.append(f"events[{ev}]: want {n} got {k}")
        if self.trace.of("state_ignored"):
            f.append(f"state_ignored: {self.trace.of('state_ignored')}")
        self.failures = f
        return f


def replay_components(cfg: VoiceConfig | None = None) -> Components:
    from pipecat.audio.vad.silero import SileroVADAnalyzer

    cfg = cfg or VoiceConfig()
    return Components(
        stt=SwitchableSTT(cfg.stt_models),
        tts=SilentTTS(),
        vad=SileroVADAnalyzer(params=cfg.vad),
        turn_analyzer=make_smart_turn(cfg.smart_turn),
    )


async def replay(
    fixture: Fixture,
    *,
    trace_path: str | Path | None = None,
    components: Components | None = None,
) -> ReplayResult:
    audio = fixture.audio
    agent = fixture.agent()

    async def script(s: Session) -> None:
        await s.play(audio)
        await s.until_settled(timeout=fixture.spec.get("settle_timeout", 30.0))

    session = await run_session(
        script,
        components=components or replay_components(),
        agent=agent,
        trace=Trace(trace_path),
    )
    result = ReplayResult(fixture, session.trace, agent)
    result.check()
    return result


def main() -> int:
    from loguru import logger

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fixtures", nargs="+")
    ap.add_argument("--trace-dir", default="traces/replay")
    ap.add_argument("--print-expect", action="store_true", help="print the observed run as an expect block")
    args = ap.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    failed = 0
    for path in args.fixtures:
        fx = Fixture.load(path)
        trace_path = Path(args.trace_dir) / f"{fx.name}.jsonl"
        trace_path.unlink(missing_ok=True)
        r = asyncio.run(replay(fx, trace_path=trace_path))
        status = "PASS" if not r.failures else "FAIL"
        print(f"{status} {fx.name}  (trace: {trace_path})")
        for t in r.trace.transitions():
            print("   ", *t)
        for e in r.trace.of("stt_final"):
            print(f"    stt_final turn={e['turn']} {e.get('text')!r} filtered={e.get('filtered')} stale={e.get('stale')}")
        for msg in r.failures:
            print("  !", msg)
        if args.print_expect:
            print(json.dumps({"transitions": [list(t) for t in r.trace.transitions()], "sends": r.sends}))
        failed += bool(r.failures)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
