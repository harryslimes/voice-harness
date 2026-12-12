"""Speech-to-text clients."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

SAMPLE_RATE = 16000
BYTES_PER_MS = SAMPLE_RATE * 2 // 1000  # PCM16 mono

# Turns that are nothing but filler are dropped. Unlike Muse's list this keeps
# "thanks", "bye", "yeah" etc.: Parakeet does not hallucinate them the way
# Whisper does, and to an agent they can be real turns.
_FILLER = frozenset({"uh", "um", "umm", "hmm", "mm", "mhm", "ah", "eh", "oh", "huh", "er"})

# Whole-turn phrases speech-to-text models make up from noise or echo (learned from
# subtitled videos): a turn that is only one of these is dropped as "hallucination".
# Kept short on purpose: "thank you", "bye", "see you" can be real turns.
_HALLUCINATIONS = frozenset({
    "thanks for watching", "thank you for watching", "thank you so much for watching",
    "thank you very much for watching", "thanks for watching everyone", "thank you all for watching",
    "subscribe", "please subscribe", "like and subscribe", "please like and subscribe",
    "don't forget to subscribe", "subscribe to my channel", "please subscribe to my channel",
    "thanks for watching please subscribe", "thank you for watching please subscribe",
    "see you in the next video", "thanks for watching see you in the next video",
})
_HALLUCINATION_PREFIXES = ("subtitles by", "captions by", "transcribed by", "transcription by")


@dataclass(frozen=True)
class STTResult:
    text: str
    ms: float  # request round trip
    audio_ms: int
    filtered: str | None = None  # why the text was discarded, if it was

    @property
    def usable(self) -> bool:
        return self.filtered is None and bool(self.text)


class STTClient(Protocol):
    async def transcribe(self, pcm16: bytes) -> STTResult: ...

    async def close(self) -> None: ...


def classify(text: str) -> str | None:
    words = re.findall(r"[a-z']+", text.lower())
    if not text.strip():
        return "empty"
    if words and all(w in _FILLER for w in words):
        return "filler"
    phrase = " ".join(w.strip("'") for w in words)
    if phrase in _HALLUCINATIONS or phrase.startswith(_HALLUCINATION_PREFIXES):
        return "hallucination"
    return None


class ParakeetSTT:
    """Client for services/stt (POST raw PCM16 16 kHz mono to /transcribe)."""

    def __init__(self, url: str = "http://127.0.0.1:4224", timeout: float = 30.0):
        self._url = url.rstrip("/")
        self._http = httpx.AsyncClient(timeout=timeout)

    async def transcribe(self, pcm16: bytes) -> STTResult:
        audio_ms = len(pcm16) // BYTES_PER_MS
        t0 = time.perf_counter()
        try:
            r = await self._http.post(f"{self._url}/transcribe", content=pcm16)
            r.raise_for_status()
            text = str(r.json().get("text", "")).strip()
        except (httpx.HTTPError, ValueError) as e:
            ms = round((time.perf_counter() - t0) * 1000, 1)
            return STTResult("", ms, audio_ms, filtered=f"error: {type(e).__name__}: {e}")
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return STTResult(text, ms, audio_ms, filtered=classify(text))

    async def close(self) -> None:
        await self._http.aclose()
