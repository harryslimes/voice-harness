"""Kokoro TTS over HTTP (services/tts)."""

from __future__ import annotations

from collections.abc import AsyncGenerator

import httpx
from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

KOKORO_SAMPLE_RATE = 24000


class KokoroHttpTTSService(TTSService):
    def __init__(
        self,
        *,
        url: str = "http://127.0.0.1:4225",
        voice: str = "af_heart",
        speed: float = 1.0,
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=TTSSettings(model="kokoro", voice=voice, language=None),
            **kwargs,
        )
        self._url = url.rstrip("/")
        self._speed = speed
        self._http = httpx.AsyncClient(timeout=60.0)

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        try:
            r = await self._http.post(
                f"{self._url}/synthesize",
                json={"text": text, "voice_id": self._settings.voice, "speed": self._speed},
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            yield ErrorFrame(error=f"Kokoro TTS failed: {e}")
            return
        await self.start_tts_usage_metrics(text)

        async def body():
            yield r.content

        async for frame in self._stream_audio_frames_from_iterator(
            body(), in_sample_rate=KOKORO_SAMPLE_RATE, context_id=context_id
        ):
            await self.stop_ttfb_metrics()
            yield frame

    async def cleanup(self):
        await self._http.aclose()
        await super().cleanup()
