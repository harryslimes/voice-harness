"""JSONL trace: one line per event, greppable and diffable across runs.

Every line has ``t`` (seconds since the trace started, monotonic), ``ev`` (event
name) and ``turn`` (user turn id, 0 before the first turn). Remaining fields are
event-specific. Keys are written in a stable order so two runs diff cleanly.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any


class Trace:
    def __init__(
        self,
        path: str | Path | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        echo: Callable[[dict[str, Any]], None] | None = None,
    ):
        self._clock = clock
        self._t0 = clock()
        self._file: IO[str] | None = None
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._file = p.open("a", buffering=1)  # line-buffered: tail -f works
        self._echo = echo
        self.events: list[dict[str, Any]] = []
        self.turn = 0

    def now(self) -> float:
        return round(self._clock() - self._t0, 4)

    def emit(self, ev: str, *, turn: int | None = None, **fields: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "t": self.now(),
            "ev": ev,
            "turn": self.turn if turn is None else turn,
        }
        record.update({k: v for k, v in fields.items() if v is not None})
        self.events.append(record)
        if self._file is not None:
            self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self._echo is not None:
            self._echo(record)
        return record

    def of(self, ev: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["ev"] == ev]

    def transitions(self) -> list[tuple[str, str, str]]:
        return [(e["from"], e["to"], e["trigger"]) for e in self.of("state")]

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
