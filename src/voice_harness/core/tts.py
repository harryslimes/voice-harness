"""TTS over HTTP: Kokoro (services/tts), OmniVoice (services/omnivoice) and VoxCPM.

Kokoro and OmniVoice share one API (POST /synthesize -> PCM16 24 kHz). VoxCPM
(the VoxCPM repo's scripts/lan_tts_server.py) streams PCM16 at its native rate
from POST /tts_stream, with one voice fixed at server start. A single TTS
service switches backend and voice mid-session. The client switches with
a ``{"type": "set_voice", "voice": "<backend>|<voice_id>"}`` message; the new
voice applies from the next sentence.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import httpx
from pipecat.frames.frames import ErrorFrame, Frame, InputTransportMessageFrame, InterruptionFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

from voice_harness.core.frames import VoiceSwitchFrame
from voice_harness.core.normalize import speakable
from voice_harness.core.stream_buffer import PlaybackClock, RateModel
from voice_harness.debug.trace import Trace

SAMPLE_RATE = 24000


@dataclass(frozen=True)
class TTSBackend:
    name: str
    url: str
    default_voice: str
    speed: float = 1.0
    kind: str = "synthesize"  # "synthesize" (Kokoro/OmniVoice API) or "voxcpm"
    label: str = ""  # display name for a fixed-voice backend (voxcpm)
    gen_speed: float | None = None  # streaming backends: expected audio s per wall s (rate model prior)
    title: str = ""  # display name of the engine, for voice pickers (GET /v1/audio/voices)
    profile: str = ""  # text normalisation rules (core/normalize.py PROFILES); "" = the name

    @property
    def text_profile(self) -> str:
        return self.profile or self.name


# Learned generation speed per streaming backend, shared by all sessions in this
# process, so a new session does not start from a guess.
_RATES: dict[str, RateModel] = {}


def rate_model(backend: TTSBackend) -> RateModel:
    if backend.name not in _RATES:
        m = RateModel()
        if backend.gen_speed is not None:
            m.gen_speed = backend.gen_speed
        _RATES[backend.name] = m
    return _RATES[backend.name]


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
        self._clock = PlaybackClock()  # unplayed audio already yielded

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
        if isinstance(frame, InterruptionFrame):
            self._clock.reset()
        if isinstance(frame, VoiceSwitchFrame):
            # Arrives after the previous segment's end, which spoke its text in order.
            self.set_voice(frame.voice)
            return
        if isinstance(frame, InputTransportMessageFrame):
            msg = frame.message
            if isinstance(msg, dict) and msg.get("type") == "set_voice" and msg.get("voice"):
                self.set_voice(str(msg["voice"])[:200])
        await super().process_frame(frame, direction)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        backend = self._backends[self._backend]
        # core/normalize.py: emoji, symbols, ellipses, units, pronunciations; per-engine rules
        spoken = speakable(text, backend.text_profile, self._voice)
        if spoken != text and self._trace is not None:
            self._trace.emit("tts_normalized", text=text, spoken=spoken)
        if not spoken:
            return  # nothing sayable (e.g. a lone emoji)
        text = spoken
        if backend.kind == "voxcpm":
            async for frame in self._run_voxcpm(backend, text, context_id):
                yield frame
            return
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

    async def _run_voxcpm(self, backend: TTSBackend, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Stream PCM16 from a VoxCPM server's /tts_stream as it is generated.

        If the backend generates slower than real time, hold back just enough
        audio (core/stream_buffer.py) that the sentence then plays without gaps.
        """
        body = {"text": text, "voice_id": self._voice, "cfg_value": 2.0, "inference_timesteps": 10,
                "prefill_chunks": 1}
        rates = rate_model(backend)
        need = rates.lead_needed(len(text))
        t0 = time.perf_counter()
        first_ms: float | None = None
        released_ms: float | None = None
        total = 0
        try:
            async with self._http.stream("POST", f"{backend.url.rstrip('/')}/tts_stream", json=body) as r:
                r.raise_for_status()
                rate = int(r.headers.get("X-Sample-Rate", "44100"))
                await self.start_tts_usage_metrics(text)

                async def chunks():
                    nonlocal first_ms, released_ms, total
                    leftover = b""
                    held: list[bytes] = []
                    held_bytes = 0
                    released = need <= 0

                    def release():
                        nonlocal released, released_ms
                        released, released_ms = True, (time.perf_counter() - t0) * 1000
                        self._clock.queued(held_bytes / 2 / rate)

                    async for data in r.aiter_bytes():
                        data = leftover + data
                        usable = len(data) - len(data) % 2  # whole PCM16 samples only
                        leftover = data[usable:]
                        if not usable:
                            continue
                        if first_ms is None:
                            first_ms = (time.perf_counter() - t0) * 1000
                        total += usable
                        piece = data[:usable]
                        if released:
                            self._clock.queued(usable / 2 / rate)
                            yield piece
                            continue
                        held.append(piece)
                        held_bytes += usable
                        if self._clock.backlog() + held_bytes / 2 / rate >= need:
                            release()
                            for h in held:
                                yield h
                            held = []
                    if held:  # stream ended before the lead was reached
                        release()
                        for h in held:
                            yield h

                async for frame in self._stream_audio_frames_from_iterator(
                    chunks(), in_sample_rate=rate, context_id=context_id
                ):
                    await self.stop_ttfb_metrics()
                    yield frame
        except httpx.HTTPError as e:
            yield ErrorFrame(error=f"TTS ({self._backend}) failed: {e}")
            return
        gen_s = time.perf_counter() - t0
        audio_s = total / 2 / rate
        rates.observe(audio_s, gen_s, len(text))
        if self._trace is not None:
            self._trace.emit("tts_synth", backend=self._backend, first_audio_ms=_round(first_ms),
                             released_ms=_round(released_ms), lead_s=round(need, 2),
                             ms=_round(gen_s * 1000), audio_s=round(audio_s, 2), chars=len(text),
                             gen_speed=round(rates.gen_speed, 2))

    async def cleanup(self):
        await self._http.aclose()
        await super().cleanup()


async def list_voices(backends: dict[str, TTSBackend]) -> list[dict]:
    """Voices from every reachable backend, as ``{"id": "backend|voice", ...}``."""
    out: list[dict] = []
    async with httpx.AsyncClient(timeout=3.0) as c:
        for b in backends.values():
            if b.kind == "voxcpm":
                try:
                    h = await c.get(f"{b.url.rstrip('/')}/health")
                    ok = h.status_code == 200 and h.json().get("ok")
                except (httpx.HTTPError, ValueError):
                    ok = False
                if not ok:
                    continue
                try:  # VoxCPM2 server lists its voices; the VoxCPM 1.5 LAN server has one fixed voice
                    r = await c.get(f"{b.url.rstrip('/')}/voices")
                    listed = r.json().get("voices", []) if r.status_code == 200 else []
                except (httpx.HTTPError, ValueError):
                    listed = []
                if not listed:
                    listed = [{"id": b.default_voice, "description": b.label or b.default_voice}]
                for v in listed:
                    out.append({"id": f"{b.name}|{v['id']}", "backend": b.name,
                                "description": v.get("description", v["id"])})
                continue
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


def _round(v: float | None) -> float | None:
    return None if v is None else round(v, 1)


def _float(v: str | None) -> float | None:
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None
