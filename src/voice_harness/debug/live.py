"""Live terminal view of a trace: current state, recent transitions, timing bars.

    uv run python -m voice_harness.debug.live traces/session.jsonl

Keys: c = copy the trace (last 400 lines) to the clipboard via OSC 52, which
works over SSH in most terminals (iTerm2, kitty, WezTerm, Windows Terminal,
tmux with set-clipboard on); q = quit.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import select
import sys
import termios
import time
import tty
from collections import deque
from pathlib import Path
from typing import Any

from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

STATE_STYLE = {
    "IDLE": "dim",
    "LISTENING": "bold green",
    "PROCESSING_STT": "yellow",
    "PROCESSING_AGENT": "cyan",
    "GENERATING": "bold cyan",
    "SPEAKING": "bold magenta",
    "INTERRUPTED": "bold red",
}
TRIGGER_STYLE = {"continuation": "bold yellow", "barge_in": "bold red", "empty_turn": "red"}

# (label, event, field) — the latest value of each is drawn as a bar.
TIMINGS = [
    ("SmartTurn wait", "turn_end", "smart_turn_wait_ms"),
    ("Turn STT", "stt_final", "ms"),
    ("Agent 1st text", "state", "agent_first_text_ms"),
    ("Agent -> audio", "state", "agent_to_audio_ms"),
    ("End to end", "state", "end_to_end_ms"),
]


class View:
    def __init__(self, keep: int = 18):
        self.state = "IDLE"
        self.turn = 0
        self.transitions: deque[dict[str, Any]] = deque(maxlen=keep)
        self.timings: dict[str, float] = {}
        self.last_text: dict[str, str] = {}
        self.lines: deque[str] = deque(maxlen=400)
        self.note = ""

    def add(self, line: str) -> None:
        self.lines.append(line)
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            return
        self.turn = e.get("turn", self.turn)
        ev = e.get("ev")
        if ev == "state":
            self.state = e["to"]
            self.transitions.append(e)
        if ev in ("stt_final", "stt_interim") and e.get("text") and not e.get("stale"):
            self.last_text["you"] = e["text"]
        if ev == "reply_end":
            self.last_text["agent"] = e.get("text", "")
        for label, tev, field in TIMINGS:
            if ev == tev and field in e:
                self.timings[label] = e[field]

    def render(self) -> Group:
        head = Text.assemble(
            ("state ", "dim"),
            (f" {self.state} ", f"reverse {STATE_STYLE.get(self.state, '')}"),
            (f"   turn {self.turn}", "dim"),
            (f"   {self.note}", "italic green") if self.note else "",
        )

        tr = Table(box=None, pad_edge=False, expand=True)
        for col, kw in (("t", {"justify": "right", "width": 8}), ("turn", {"width": 4}),
                        ("transition", {}), ("trigger", {}), ("ms in state", {"justify": "right"})):
            tr.add_column(col, style="dim" if col in ("t", "turn") else None, **kw)
        for e in self.transitions:
            tr.add_row(
                f"{e['t']:.2f}",
                str(e.get("turn", "")),
                Text.assemble((e["from"], STATE_STYLE.get(e["from"], "")), " -> ",
                              (e["to"], STATE_STYLE.get(e["to"], ""))),
                Text(e["trigger"], style=TRIGGER_STYLE.get(e["trigger"], "")),
                f"{e.get('in_state_ms', 0):.0f}",
            )

        bars = Table(box=None, show_header=False, expand=True)
        bars.add_column(width=15)
        bars.add_column(ratio=1)
        bars.add_column(justify="right", width=8)
        scale = max([2000.0, *self.timings.values()])
        for label, _, _ in TIMINGS:
            v = self.timings.get(label)
            width = 0 if v is None else max(1, int(40 * v / scale))
            bars.add_row(label, Text("█" * width, style="cyan"), "-" if v is None else f"{v:.0f} ms")

        said = Table(box=None, show_header=False, expand=True)
        said.add_column(width=6, style="dim")
        said.add_column(ratio=1, overflow="fold")
        for who in ("you", "agent"):
            if who in self.last_text:
                said.add_row(who, self.last_text[who][:300])

        return Group(
            head,
            Panel(tr, title="transitions", border_style="dim"),
            Panel(bars, title="latest timings", border_style="dim"),
            Panel(said, title="last said", border_style="dim"),
            Text("c copy trace   q quit", style="dim"),
        )


def osc52(text: str) -> str:
    return f"\x1b]52;c;{base64.b64encode(text.encode()).decode()}\x07"


def follow(path: Path, from_start: bool):
    while not path.exists():
        yield None
    with path.open() as f:
        if not from_start:
            f.seek(0, os.SEEK_END)
        while True:
            line = f.readline()
            yield line.rstrip("\n") if line else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--tail", action="store_true", help="start at the end instead of replaying the file")
    args = ap.parse_args()

    view = View()
    fd = sys.stdin.fileno()
    interactive = sys.stdin.isatty()
    old = termios.tcgetattr(fd) if interactive else None
    if interactive:
        tty.setcbreak(fd)
    try:
        with Live(view.render(), refresh_per_second=10, screen=False) as live:
            lines = follow(Path(args.trace), from_start=not args.tail)
            while True:
                got = False
                for _ in range(200):
                    line = next(lines)
                    if line is None:
                        break
                    view.add(line)
                    got = True
                if interactive and select.select([sys.stdin], [], [], 0)[0]:
                    key = sys.stdin.read(1)
                    if key == "q":
                        break
                    if key == "c":
                        sys.stdout.write(osc52("\n".join(view.lines) + "\n"))
                        sys.stdout.flush()
                        view.note = f"copied {len(view.lines)} lines"
                        got = True
                if got:
                    live.update(view.render())
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if old is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return 0


if __name__ == "__main__":
    sys.exit(main())
