"""Generate speaker-verification fixtures from this server's TTS voices (16 kHz mono WAV).

    uv run python scripts/make_speaker_fixtures.py [--base http://127.0.0.1:8771]

tests/fixtures/speaker/:
  owner_enrol.wav       ~21 s of the "owner" (Kokoro am_michael), for enrolment
  owner_<n>.wav         other sentences by the owner, for verification
  other_<voice>_<n>.wav the same kind of sentences by other voices (a second man, a woman)
"""

from __future__ import annotations

import argparse
import io
import wave
from pathlib import Path

import httpx
import numpy as np

from voice_harness.core.speaker import read_wav, speech_only

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "speaker"
OWNER = "kokoro|am_michael"
OTHERS = {"george": "kokoro|bm_george", "heart": "kokoro|af_heart"}
ENROL = [
    "Good morning. I'd like to set up the voice assistant so that it only answers me.",
    "I usually work from the kitchen table, and there's often a radio on in the background.",
    "Most days I ask about the build, my calendar, and whatever I was working on yesterday.",
    "Sometimes the kids are shouting in the next room, so it really needs to know my voice.",
    "This paragraph is long enough to give the model twenty seconds of me talking normally.",
    "Thanks, that should be plenty. Let's see how well it works.",
]
TESTS = [
    "Can you check whether the deploy finished?",
    "No, stop, that's the wrong file.",
    "Remind me to call the plumber tomorrow at nine.",
]


def wav16(pcm: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.clip(pcm, -32768, 32767).astype("<i2").tobytes())
    return buf.getvalue()


def say(c: httpx.Client, voice: str, text: str) -> np.ndarray:
    r = c.post("/v1/audio/speech", json={"input": text, "voice": voice, "response_format": "wav"})
    r.raise_for_status()
    return speech_only(read_wav(r.content))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8771")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=args.base, timeout=60) as c:
        gap = np.zeros(4000, np.float32)
        enrol = np.concatenate([np.concatenate([say(c, OWNER, t), gap]) for t in ENROL])
        (OUT / "owner_enrol.wav").write_bytes(wav16(enrol))
        for i, t in enumerate(TESTS):
            (OUT / f"owner_{i}.wav").write_bytes(wav16(say(c, OWNER, t)))
            for name, v in OTHERS.items():
                (OUT / f"other_{name}_{i}.wav").write_bytes(wav16(say(c, v, t)))
    for p in sorted(OUT.glob("*.wav")):
        print(p.name, f"{len(read_wav(p.read_bytes())) / 16000:.1f} s")


if __name__ == "__main__":
    main()
