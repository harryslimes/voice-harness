"""TTS over HTTP: Kokoro (services/tts) and OmniVoice (services/omnivoice).

Both services share one API (POST /synthesize -> PCM16 24 kHz), so a single
TTS service can switch backend and voice mid-session. The client switches with
a ``{"type": "set_voice", "voice": "<backend>|<voice_id>"}`` message; the new
voice applies from the next sentence.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from dataclasses import dataclass

import httpx
from pipecat.frames.frames import ErrorFrame, Frame, InputTransportMessageFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

from voice_harness.debug.trace import Trace

SAMPLE_RATE = 24000


@dataclass(frozen=True)
class TTSBackend:
    name: str
    url: str
    default_voice: str
    speed: float = 1.0


def parse_voice(spec: str | None, backends: dict[str, TTSBackend], default: str) -> tuple[str, str]:
    """``"omnivoice|clone:her"`` -> (backend, voice). Falls back to ``default``."""
    for candidate in (spec, default):
        if not candidate:
            continue
        backend, _, voice = candidate.partition("|")
        if backend in backends:
            return backend, voice or backends[backend].default_voice
    first = next(iter(backends.values()))
    return first.name, first.default_voice


class HttpTTSService(TTSService):
    def __init__(
        self,
        *,
        backends: dict[str, TTSBackend],
        voice: str | None = None,
        default: str = "kokoro|af_heart",
        trace: Trace | None = None,
        **kwargs,
    ):
        self._backends = backends
        self._backend, self._voice = parse_voice(voice, backends, default)
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=TTSSettings(model=self._backend, voice=self._voice, language=None),
            **kwargs,
        )
        self._trace = trace
        self._http = httpx.AsyncClient(timeout=60.0)

    @property
    def voice_spec(self) -> str:
        return f"{self._backend}|{self._voice}"

    def set_voice(self, spec: str) -> None:
        self._backend, self._voice = parse_voice(spec, self._backends, self.voice_spec)
        if self._trace is not None:
            self._trace.emit("tts_voice", voice=self.voice_spec)

    def can_generate_metrics(self) -> bool:
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, InputTransportMessageFrame):
            msg = frame.message
            if isinstance(msg, dict) and msg.get("type") == "set_voice" and msg.get("voice"):
                self.set_voice(str(msg["voice"])[:200])
        await super().process_frame(frame, direction)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        backend = self._backends[self._backend]
        try:
            r = await self._http.post(
                f"{backend.url.rstrip('/')}/synthesize",
                json={"text": text, "voice_id": self._voice, "speed": backend.speed},
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            yield ErrorFrame(error=f"TTS ({self._backend}) failed: {e}")
            return
        if self._trace is not None:
            self._trace.emit("tts_synth", backend=self._backend, ms=_float(r.headers.get("X-Infer-Ms")),
                             audio_s=round(len(r.content) / 2 / SAMPLE_RATE, 2), chars=len(text))
        await self.start_tts_usage_metrics(text)

        async def body():
            yield r.content

        async for frame in self._stream_audio_frames_from_iterator(
            body(), in_sample_rate=SAMPLE_RATE, context_id=context_id
        ):
            await self.stop_ttfb_metrics()
            yield frame

    async def cleanup(self):
        await self._http.aclose()
        await super().cleanup()


async def list_voices(backends: dict[str, TTSBackend]) -> list[dict]:
    """Voices from every reachable backend, as ``{"id": "backend|voice", ...}``."""
    out: list[dict] = []
    async with httpx.AsyncClient(timeout=3.0) as c:
        for b in backends.values():
            try:
                r = await c.get(f"{b.url.rstrip('/')}/voices")
                r.raise_for_status()
                health = await c.get(f"{b.url.rstrip('/')}/health")
            except httpx.HTTPError:
                continue
            if health.status_code != 200:
                continue
            for v in r.json().get("voices", []):
                out.append({"id": f"{b.name}|{v['id']}", "backend": b.name,
                            "description": v.get("description", v["id"])})
    return out


def _float(v: str | None) -> float | None:
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None
