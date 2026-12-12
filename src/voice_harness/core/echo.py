"""Echo guard: drop transcripts that are our own speech coming back through the mic.

A headset mic can pick up the earcups at high volume, and a Realtime client
keeps playing what it has buffered for a moment after we cut the reply (we send
up to a second ahead, and its player drains before it hears speech_started).
So a "user turn" can be the bot's last few words.

PlaybackObserver records each reply's sentences with their offset in the reply
audio and when the reply started and stopped playing. For speech that starts at
time ``t``, the sentences that could have been audible at the client are those
around position ``t - start`` (allowing for the client being behind us), as long
as the reply hadn't stopped more than ``tail_s`` before. A transcript whose words
mostly appear, in order, in those sentences is echo.

When the client cancels echo itself (``?aec=client``), similarity is not enough:
the user may well repeat the reply's words ("stop, quick question"). Then only
``exact_echo`` applies: 6+ words in a row, near-verbatim, of a reply that was
playing at the time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

_WORD = re.compile(r"[a-z0-9']+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("’", "'"))


@dataclass
class _Reply:
    start: float | None = None  # trace time the reply began playing
    stop: float | None = None  # trace time it stopped (finished or cut)
    chunks: list[tuple[float, str]] = field(default_factory=list)  # (offset s, text)


class EchoGuard:
    def __init__(self, *, lookback_s: float = 8.0, ahead_s: float = 1.5, tail_s: float = 2.5,
                 min_words: int = 2, min_ratio: float = 0.75, short_words: int = 6,
                 short_ratio: float = 0.5, near_tail_s: float = 1.5):
        self.lookback_s = lookback_s  # how far behind our playhead the client may be (and echo may reach)
        self.ahead_s = ahead_s  # audio we sent ahead of our playhead (Realtime lead + slack)
        self.tail_s = tail_s  # how long after we stop the client may keep playing
        self.min_words = min_words  # shorter transcripts ("yes", "no") are never called echo
        self.min_ratio = min_ratio
        # Short transcripts are often a muffled, half-misheard fragment ("Rick already has"
        # for "which already has"): there, two words in a row matching and half the words
        # matching is enough.
        self.short_words = short_words
        self.short_ratio = short_ratio
        self.near_tail_s = near_tail_s  # near_playback(): how long after we stop it still counts
        self._replies: list[_Reply] = []

    # -- fed by PlaybackObserver ---------------------------------------------
    def new_reply(self) -> None:
        self._replies = [*self._replies[-1:], _Reply()]

    def sentence(self, offset: float, text: str) -> None:
        if not self._replies:
            self.new_reply()
        self._replies[-1].chunks.append((offset, text))

    def playing(self, now: float, played_s: float = 0.0) -> None:
        r = self._replies[-1] if self._replies else None
        if r is not None and r.start is None:
            r.start = now - played_s
        if r is not None:
            r.stop = None

    def stopped(self, now: float) -> None:
        if self._replies and self._replies[-1].start is not None:
            self._replies[-1].stop = now

    # -- queried by TurnProcessor --------------------------------------------
    def audible(self, t: float) -> list[str]:
        """Sentences that may have been coming out of the client's speaker at trace time t."""
        out: list[str] = []
        for r in self._replies:
            if r.start is None or t < r.start:
                continue
            if r.stop is not None and t > r.stop + self.tail_s:
                continue
            pos = t - r.start
            for i, (off, text) in enumerate(r.chunks):
                end = r.chunks[i + 1][0] if i + 1 < len(r.chunks) else float("inf")
                if off <= pos + self.ahead_s and end >= pos - self.lookback_s:
                    out.append(text)
        return out

    def near_playback(self, t: float) -> bool:
        """Was our audio playing at the client at trace time t (or just before)?"""
        for r in self._replies:
            if r.start is not None and r.start <= t and (r.stop is None or t <= r.stop + self.near_tail_s):
                return True
        return False

    def playing_at(self, t: float) -> list[str]:
        """Sentences around the playhead of a reply that was playing at trace time t
        (no tail after it stopped)."""
        out: list[str] = []
        for r in self._replies:
            if r.start is None or t < r.start or (r.stop is not None and t > r.stop):
                continue
            pos = t - r.start
            for i, (off, text) in enumerate(r.chunks):
                end = r.chunks[i + 1][0] if i + 1 < len(r.chunks) else float("inf")
                if off <= pos + self.ahead_s and end >= pos - self.lookback_s:
                    out.append(text)
        return out

    def exact_echo(self, transcript: str, t: float, *, min_run: int = 6) -> str | None:
        """For clients with their own echo canceller: the playing reply text the
        transcript reproduces near-verbatim (min_run+ words in a row, and at most one
        word in ten not matched), else None."""
        said = words(transcript)
        if len(said) < min_run:
            return None
        heard = [w for s in self.playing_at(t) for w in words(s)]
        if not heard:
            return None
        blocks = SequenceMatcher(None, heard, said, autojunk=False).get_matching_blocks()
        longest = max(blocks, key=lambda b: b.size)
        matched = sum(b.size for b in blocks)
        if longest.size >= min_run and matched >= len(said) - max(1, len(said) // 10):
            return " ".join(heard[longest.a:longest.a + longest.size])
        return None

    def is_echo(self, transcript: str, t: float) -> bool:
        said = words(transcript)
        if len(said) < self.min_words:
            return False
        heard = [w for s in self.audible(t) for w in words(s)]
        if not heard:
            return False
        blocks = SequenceMatcher(None, heard, said, autojunk=False).get_matching_blocks()
        matched = sum(b.size for b in blocks)
        longest = max((b.size for b in blocks), default=0)
        ratio = self.short_ratio if len(said) <= self.short_words else self.min_ratio
        return longest >= self.min_words and matched / len(said) >= ratio
