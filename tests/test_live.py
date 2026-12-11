import io
import json

from rich.console import Console

from voice_harness.debug.live import View, osc52


def test_view_renders_a_trace():
    events = [
        {"t": 0.1, "ev": "state", "turn": 1, "from": "IDLE", "to": "LISTENING", "trigger": "vad_start", "in_state_ms": 100},
        {"t": 1.0, "ev": "turn_end", "turn": 1, "smart_turn_wait_ms": 220.0},
        {"t": 1.2, "ev": "stt_final", "turn": 1, "text": "hello there", "ms": 190.0},
        {"t": 2.0, "ev": "state", "turn": 1, "from": "GENERATING", "to": "SPEAKING", "trigger": "bot_started",
         "in_state_ms": 20, "end_to_end_ms": 900.0},
    ]
    view = View()
    for e in events:
        view.add(json.dumps(e))
    view.add("not json")
    out = io.StringIO()
    Console(file=out, width=100, color_system=None).print(view.render())
    text = out.getvalue()
    assert view.state == "SPEAKING"
    assert "hello there" in text and "900 ms" in text and "bot_started" in text


def test_osc52():
    assert osc52("hi") == "\x1b]52;c;aGk=\x07"
