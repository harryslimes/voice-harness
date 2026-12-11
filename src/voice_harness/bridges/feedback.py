"""Persistent voice feedback: ratings and notes per voice, and A/B comparisons.

Stored as one JSON file (default ``state/voice_feedback.json``, gitignored;
``VH_FEEDBACK_PATH`` overrides), so what the user said about a voice carries over
between sessions. ``summary()`` condenses it per voice and per model for the
audition agent; preference scores come from the A/B results (Elo).
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(os.environ.get("VH_FEEDBACK_PATH", "state/voice_feedback.json"))
ELO_START, ELO_K = 1500.0, 32.0


@dataclass
class VoiceSummary:
    voice: str
    ratings: int = 0
    mean: float | None = None
    notes: tuple[str, ...] = ()
    elo: float | None = None
    ab_wins: int = 0
    ab_losses: int = 0


class FeedbackStore:
    def __init__(self, path: Path | str = DEFAULT_PATH):
        self.path = Path(path)
        self.data: dict = {"ratings": [], "comparisons": []}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text())
                self.data["ratings"] = list(loaded.get("ratings", []))
                self.data["comparisons"] = list(loaded.get("comparisons", []))
            except (OSError, ValueError):
                pass  # unreadable: start fresh rather than fail the session

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False))
        tmp.replace(self.path)

    def rate(self, voice: str, rating: int | None, notes: str = "", session: str = "") -> dict:
        if rating is not None:
            rating = max(1, min(5, int(rating)))
        entry = {"t": time.time(), "voice": voice, "rating": rating, "notes": notes.strip()[:500],
                 "session": session}
        self.data["ratings"].append(entry)
        self._save()
        return entry

    def compare(self, a: str, b: str, winner: str, notes: str = "", session: str = "") -> dict:
        if winner not in ("a", "b", "tie"):
            raise ValueError("winner must be 'a', 'b' or 'tie'")
        entry = {"t": time.time(), "a": a, "b": b, "winner": winner, "notes": notes.strip()[:500],
                 "session": session}
        self.data["comparisons"].append(entry)
        self._save()
        return entry

    def elo(self) -> dict[str, float]:
        score: dict[str, float] = defaultdict(lambda: ELO_START)
        for c in self.data["comparisons"]:
            a, b = c["a"], c["b"]
            ea = 1 / (1 + 10 ** ((score[b] - score[a]) / 400))
            sa = {"a": 1.0, "b": 0.0, "tie": 0.5}[c["winner"]]
            score[a] += ELO_K * (sa - ea)
            score[b] += ELO_K * ((1 - sa) - (1 - ea))
        return dict(score)

    def summary(self) -> dict[str, VoiceSummary]:
        out: dict[str, VoiceSummary] = {}
        by_voice: dict[str, list[dict]] = defaultdict(list)
        for r in self.data["ratings"]:
            by_voice[r["voice"]].append(r)
        for voice, rs in by_voice.items():
            scores = [r["rating"] for r in rs if r.get("rating") is not None]
            notes = tuple(r["notes"] for r in rs if r.get("notes"))[-3:]
            out[voice] = VoiceSummary(voice, len(scores), sum(scores) / len(scores) if scores else None,
                                      notes)
        elo = self.elo()
        for c in self.data["comparisons"]:
            for side in ("a", "b"):
                v = c[side]
                s = out.setdefault(v, VoiceSummary(v))
                if c["winner"] == side:
                    s.ab_wins += 1
                elif c["winner"] != "tie":
                    s.ab_losses += 1
        for v, e in elo.items():
            out.setdefault(v, VoiceSummary(v)).elo = round(e)
        return out

    def model_summary(self) -> dict[str, tuple[int, float]]:
        """Per TTS backend: (number of ratings, mean rating)."""
        acc: dict[str, list[int]] = defaultdict(list)
        for r in self.data["ratings"]:
            if r.get("rating") is not None:
                acc[r["voice"].split("|", 1)[0]].append(r["rating"])
        return {m: (len(v), sum(v) / len(v)) for m, v in acc.items()}
