"""In-process transports for tests and replay: no device, no network.

``AudioFeedInput`` pushes PCM16 into the pipeline at (optionally) real-time pace.
``NullAudioOutput`` is Pipecat's real ``BaseOutputTransport`` with a writer that
discards audio but sleeps for its duration, so BotStarted/StoppedSpeaking come
from Pipecat's own logic exactly as they would with a live client.
"""

from __future__ import annotations

import asyncio
import time

from pipecat.frames.frames import InputAudioRawFrame, OutputAudioRawFrame, StartFrame
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams

IN_RATE = 16000
OUT_RATE = 24000


def virtual_params() -> TransportParams:
    return TransportParams(
        audio_in_enabled=True,
        audio_in_sample_rate=IN_RATE,
        audio_in_channels=1,
        audio_out_enabled=True,
        audio_out_sample_rate=OUT_RATE,
        audio_out_channels=1,
    )


class AudioFeedInput(BaseInputTransport):
    def __init__(self, params: TransportParams | None = None, **kwargs):
        super().__init__(params or virtual_params(), **kwargs)
        self.ready = asyncio.Event()

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self.ready.set()

    async def feed(self, pcm16: bytes, *, chunk_ms: int = 20, realtime: bool = True) -> None:
        """Push audio in ``chunk_ms`` frames; paced to wall-clock when ``realtime``."""
        await self.ready.wait()
        step = IN_RATE * 2 * chunk_ms // 1000
        t_next = time.monotonic()
        for i in range(0, len(pcm16), step):
            chunk = pcm16[i : i + step]
            if len(chunk) < step:
                chunk = chunk + b"\x00" * (step - len(chunk))
            await self.push_audio_frame(
                InputAudioRawFrame(audio=chunk, sample_rate=IN_RATE, num_channels=1)
            )
            if realtime:
                t_next += chunk_ms / 1000
                await asyncio.sleep(max(0.0, t_next - time.monotonic()))
            else:
                await asyncio.sleep(0)

    async def silence(self, seconds: float, **kw) -> None:
        await self.feed(b"\x00\x00" * int(IN_RATE * seconds), **kw)


class NullAudioOutput(BaseOutputTransport):
    def __init__(self, params: TransportParams | None = None, *, speed: float = 1.0, **kwargs):
        super().__init__(params or virtual_params(), **kwargs)
        self._speed = speed
        self._write_interval = 0.0
        self._write_at = 0.0
        self.audio_bytes = 0

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)

    async def start(self, frame: StartFrame):
        await super().start(frame)
        bytes_per_second = self.sample_rate * 2
        self._write_interval = self.audio_chunk_size / bytes_per_second / self._speed
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        self.audio_bytes += len(frame.audio)
        now = time.monotonic()
        delay = max(0.0, self._write_at - now)
        await asyncio.sleep(delay)
        self._write_at = (time.monotonic() if delay == 0 else self._write_at) + self._write_interval
        return True
