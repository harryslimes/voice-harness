"""Generate replay fixtures with Kokoro: WAV (16 kHz mono) + JSON spec.

    uv run python scripts/make_fixtures.py [name ...]

Each fixture is a list of parts: ("say", text) synthesized with Kokoro (leading
and trailing silence trimmed, so pauses are exact) or ("pause", seconds).
Existing "expect" blocks in the JSON specs are preserved on regeneration.
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import httpx
import numpy as np
import soxr

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "replay"
TTS = "http://127.0.0.1:4225"
VOICE = "af_heart"

LONG_STORY = (
    "Once upon a time there was a lighthouse keeper who lived alone on a small rocky island. "
    "Every evening she climbed the long spiral stairs to light the great lamp. "
    "Ships passed by in the night, and their captains always knew they were safe. "
    "One winter a terrible storm rolled in from the north, and the waves grew taller than the tower. "
    "The keeper stayed awake all night, polishing the glass and keeping the flame alive. "
    "In the morning a small fishing boat drifted into the harbour, and the crew waved up at her."
)

FIXTURES = {
    "mid_sentence_pause": {
        "parts": [
            ("pause", 0.5),
            ("say", "I'd like to check the build logs for, um,"),
            ("pause", 0.7),
            ("say", "the payment service, please."),
            ("pause", 0.5),
        ],
        "agent": {"replies": ["Sure, checking the payment service logs now."]},
        "about": "A pause mid-sentence must not end the turn: one turn, one send. "
        "(The fragment ends in a filler: Kokoro reads a bare fragment like "
        "'...logs for' with final intonation, which SmartTurn rightly calls complete.)",
    },
    "continuation": {
        "parts": [
            ("pause", 0.5),
            ("say", "What's the weather like today?"),
            ("pause", 1.5),
            ("say", "And what about tomorrow?"),
            ("pause", 0.5),
        ],
        "agent": {"first_delay": 3.0, "replies": ["(cancelled)", "Sunny today, rain tomorrow."]},
        "about": "Speech resumes after the turn was sent but before reply audio: "
        "cancel, re-transcribe the whole turn, re-send.",
    },
    "barge_in": {
        "parts": [
            ("pause", 0.5),
            ("say", "Tell me a long story about a lighthouse."),
            ("pause", 4.0),
            ("say", "Stop, that's enough for now."),
            ("pause", 0.5),
        ],
        "agent": {"replies": [LONG_STORY, "Okay, stopping there."]},
        "about": "User speaks over the reply: speech stops, interruption is confirmed "
        "by the new turn's transcript, a new turn is sent.",
    },
    "empty_turn": {
        # "Um." not "Umm.": Kokoro's "Umm." reads as "Amen." to Cohere Transcribe 2
        "parts": [("pause", 0.5), ("say", "Um."), ("pause", 0.5)],
        "agent": {"replies": ["(should not be called)"]},
        "about": "A turn whose transcript is empty or filler returns to IDLE (Muse bug 1).",
    },
}


def synth(client: httpx.Client, text: str) -> np.ndarray:
    r = client.post(f"{TTS}/synthesize", json={"text": text, "voice_id": VOICE, "speed": 1.0})
    r.raise_for_status()
    x = np.frombuffer(r.content, dtype=np.int16).astype(np.float32) / 32768.0
    y = soxr.resample(x, 24000, 16000, quality="HQ")
    active = np.flatnonzero(np.abs(y) > 0.01)
    return y[active[0] : active[-1] + 1] if active.size else y


def build(name: str, fx: dict, client: httpx.Client) -> None:
    chunks = []
    for kind, value in fx["parts"]:
        if kind == "pause":
            chunks.append(np.zeros(int(16000 * value), dtype=np.float32))
        else:
            chunks.append(synth(client, value))
    audio = np.concatenate(chunks)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    wav_path = OUT / f"{name}.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())

    spec_path = OUT / f"{name}.json"
    old = json.loads(spec_path.read_text()) if spec_path.exists() else {}
    spec = {
        "about": fx["about"],
        "wav": wav_path.name,
        "generated_by": f"scripts/make_fixtures.py (Kokoro {VOICE})",
        "parts": [list(p) for p in fx["parts"]],
        "agent": fx["agent"],
    }
    if "expect" in old:
        spec["expect"] = old["expect"]
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"{name}: {len(pcm) / 16000:.1f}s -> {wav_path}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(FIXTURES)
    with httpx.Client(timeout=60) as client:
        for name in names:
            build(name, FIXTURES[name], client)


if __name__ == "__main__":
    main()
