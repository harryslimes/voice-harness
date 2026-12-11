"""Rate-aware buffering for TTS backends that stream slower than real time.

A backend that generates g seconds of audio per wall-clock second (g < 1 on
GB10 for VoxCPM2) underruns if playback starts on the first chunk. Starting with
B seconds buffered, the buffer drains at (1 - g) per second while generation
adds g, so a sentence of length L plays through without a gap when

    B >= L * (1 - g)

Audio already queued for playback (the tail of the previous sentence) counts
towards B. L is unknown until generation ends, so it is estimated from the text
length; both g and seconds-per-character are learned per backend as sentences
complete. A margin covers estimation error and GPU contention.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass


class PlaybackClock:
    """Estimates how much yielded audio has not been played yet."""

    def __init__(self, now: Callable[[], float] = time.monotonic):
        self._now = now
        self._end = 0.0

    def backlog(self) -> float:
        return max(0.0, self._end - self._now())

    def queued(self, seconds: float) -> None:
        self._end = max(self._end, self._now()) + seconds

    def reset(self) -> None:
        self._end = 0.0


@dataclass
class RateModel:
    gen_speed: float = 0.75  # audio seconds generated per wall second
    sec_per_char: float = 0.065
    margin: float = 1.3
    alpha: float = 0.3  # EMA weight of each new observation

    def lead_needed(self, chars: int) -> float:
        """Seconds of audio to hold (incl. backlog) before playing a sentence."""
        if self.gen_speed >= 1.0:
            return 0.0
        est_len = chars * self.sec_per_char
        return est_len * (1.0 - self.gen_speed) * self.margin

    def observe(self, audio_s: float, gen_s: float, chars: int) -> None:
        if audio_s <= 0 or gen_s <= 0 or chars <= 0:
            return
        a = self.alpha
        self.gen_speed = (1 - a) * self.gen_speed + a * (audio_s / gen_s)
        self.sec_per_char = (1 - a) * self.sec_per_char + a * (audio_s / chars)
