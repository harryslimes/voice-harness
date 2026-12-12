"""Speech-to-text models a connection can choose from.

Every model is an HTTP service with the same API (POST raw PCM16 16 kHz mono to
/transcribe, GET /health). The list comes from the environment:

  VH_STT_MODELS=cohere-2=http://127.0.0.1:4230,parakeet-v2=http://127.0.0.1:4224
      id=url pairs, comma separated; optionally id=url=description
  VH_STT_DEFAULT=cohere-2      (default: the first one)

Without VH_STT_MODELS: the GB10 set (Cohere Transcribe 2 on :4230, Parakeet v2 on
:4224). The older VH_STT_URL still works: it picks the default by URL.

Per connection, SwitchableSTT holds the chosen model. If a request to a model that
is not the default fails, the connection switches to the default, retries the same
audio there, and traces "stt_fallback" (the Realtime client gets an error event).
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass

import httpx
from loguru import logger

from voice_harness.core.stt import ParakeetSTT, STTResult

DESCRIPTIONS = {
    "cohere-2": "Cohere Transcribe 2 (2B)",
    "cohere-2-4bit": "Cohere Transcribe 2 (2B, 4-bit)",
    "cohere-2-nano": "Cohere Transcribe 2 Nano",
    "parakeet-v2": "Parakeet TDT 0.6B v2",
    "parakeet-v2-coreml": "Parakeet TDT 0.6B v2 (Core ML, Neural Engine)",
    "parakeet-v3": "Parakeet TDT 0.6B v3",
}
GB10_MODELS = {"cohere-2": "http://127.0.0.1:4230", "parakeet-v2": "http://127.0.0.1:4224"}
# Names generic OpenAI clients send by default; they mean "the server's default".
OPENAI_NAMES = frozenset({"whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe",
                          "gpt-4o-transcribe-diarize", "gpt-realtime-transcribe"})


@dataclass(frozen=True)
class STTModel:
    id: str
    url: str
    description: str


class UnknownSTTModel(ValueError):
    pass


@dataclass(frozen=True)
class STTModels:
    models: dict[str, STTModel]
    default: str

    @classmethod
    def from_env(cls, env=os.environ) -> STTModels:
        spec = env.get("VH_STT_MODELS", "").strip()
        models: dict[str, STTModel] = {}
        if spec:
            for part in spec.split(","):
                fields = [f.strip() for f in part.strip().split("=", 2)]
                if len(fields) < 2 or not fields[0] or not fields[1]:
                    raise ValueError(f"VH_STT_MODELS: expected id=url, got {part!r}")
                mid, url = fields[0], fields[1]
                desc = fields[2] if len(fields) > 2 and fields[2] else DESCRIPTIONS.get(mid, mid)
                models[mid] = STTModel(mid, url.rstrip("/"), desc)
        else:
            models = {mid: STTModel(mid, url, DESCRIPTIONS[mid]) for mid, url in GB10_MODELS.items()}
        default = env.get("VH_STT_DEFAULT", "").strip()
        legacy = env.get("VH_STT_URL", "").strip().rstrip("/")
        if not default and legacy and not spec:
            default = next((m.id for m in models.values() if m.url == legacy), "")
            if not default:
                models["custom"] = STTModel("custom", legacy, "Speech-to-text at " + legacy)
                default = "custom"
        default = default or next(iter(models))
        if default not in models:
            raise ValueError(f"VH_STT_DEFAULT={default!r} is not in VH_STT_MODELS ({', '.join(models)})")
        return cls(models, default)

    def resolve(self, requested: str | None) -> str:
        """The model id for a client's choice; None, "" and OpenAI's own names mean the default."""
        if requested is None or not str(requested).strip() or requested in OPENAI_NAMES:
            return self.default
        if requested not in self.models:
            raise UnknownSTTModel(
                f"unknown transcription model {requested!r}; available: {', '.join(self.models)}")
        return requested

    async def listing(self, timeout: float = 1.5) -> list[dict]:
        async def up(m: STTModel) -> bool:
            try:
                async with httpx.AsyncClient(timeout=timeout) as c:
                    r = await c.get(f"{m.url}/health")
                    return r.status_code == 200 and r.json().get("status") == "ok"
            except (httpx.HTTPError, ValueError):
                return False

        ups = await asyncio.gather(*(up(m) for m in self.models.values()))
        return [{"id": m.id, "object": "model", "description": m.description,
                 "default": m.id == self.default, "available": ok}
                for m, ok in zip(self.models.values(), ups, strict=True)]


class SwitchableSTT:
    """STTClient for one connection: the chosen model, with fallback to the default."""

    def __init__(self, models: STTModels, model: str | None = None, trace=None):
        self._models = models
        self._model = models.resolve(model)
        self._trace = trace
        self._clients: dict[str, ParakeetSTT] = {}

    @property
    def model(self) -> str:
        return self._model

    @property
    def models(self) -> STTModels:
        return self._models

    def select(self, requested: str | None) -> str:
        """Switch to ``requested`` (UnknownSTTModel if there is no such model)."""
        new = self._models.resolve(requested)
        if new != self._model and self._trace is not None:
            self._trace.emit("stt_model", model=new, previous=self._model)
        self._model = new
        return new

    def _client(self, mid: str) -> ParakeetSTT:
        if mid not in self._clients:
            self._clients[mid] = ParakeetSTT(self._models.models[mid].url)
        return self._clients[mid]

    async def transcribe(self, pcm16: bytes) -> STTResult:
        mid = self._model
        result = await self._client(mid).transcribe(pcm16)
        failed = (result.filtered or "").startswith("error:")
        if not failed or mid == self._models.default:
            return result
        default = self._models.default
        logger.warning(f"speech-to-text model {mid} failed ({result.filtered}); falling back to {default}")
        if self._model == mid:
            self._model = default
        if self._trace is not None:
            self._trace.emit("stt_fallback", failed=mid, model=default, error=result.filtered)
        return await self._client(default).transcribe(pcm16)

    async def close(self) -> None:
        for c in self._clients.values():
            await c.close()
