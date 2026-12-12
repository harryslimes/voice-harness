"""Add a cloned voice for OmniVoice from a reference recording.

    uv run python scripts/add_voice.py path/to/clip.(wav|m4a|mp3|...) NAME [--max-seconds 10]

Converts to mono, trims to at most --max-seconds at a pause (OmniVoice works
best with 3-10 s), transcribes it with the local Parakeet service, writes
voices/NAME.wav + voices/NAME.txt, and restarts the OmniVoice container so the
voice appears as "omnivoice|clone:NAME". voices/ is gitignored.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import wave
from pathlib import Path

import httpx
import numpy as np
import soxr

ROOT = Path(__file__).resolve().parent.parent
VOICES = ROOT / "voices"


def decode(path: Path) -> np.ndarray:
    """Any audio file -> mono float32 at 24 kHz (via ffmpeg in the OmniVoice image if needed)."""
    try:
        import soundfile as sf

        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:  # noqa: BLE001 - fall back to ffmpeg for m4a/mp3/...
        # no ffmpeg on the host: borrow the one in the OmniVoice image, via stdin/stdout
        raw = subprocess.run(
            ["docker", "run", "--rm", "-i", "--entrypoint", "ffmpeg", "voice-harness/omnivoice-tts:local",
             "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "24000", "pipe:1"],
            input=path.read_bytes(), check=True, capture_output=True,
        ).stdout
        return np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    return soxr.resample(x, sr, 24000) if sr != 24000 else x


def trim(x: np.ndarray, max_s: float, sr: int = 24000) -> np.ndarray:
    """Strip edge silence; if longer than max_s, cut at the quietest 100 ms before max_s."""
    frame = sr // 100
    energy = np.array([np.sqrt(np.mean(x[i : i + frame] ** 2)) for i in range(0, len(x) - frame, frame)])
    active = np.flatnonzero(energy > max(0.01, energy.max() * 0.05))
    if active.size:
        x = x[max(0, active[0] - 10) * frame : (active[-1] + 10) * frame]
    if len(x) <= max_s * sr:
        return x
    energy = np.array([np.sqrt(np.mean(x[i : i + frame] ** 2)) for i in range(0, len(x) - frame, frame)])
    lo, hi = int(max_s * 0.6 * 100), int(max_s * 100)
    win = np.convolve(energy, np.ones(10) / 10, mode="same")[lo:hi]
    cut = (lo + int(np.argmin(win))) * frame
    return x[:cut]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", type=Path)
    ap.add_argument("name")
    ap.add_argument("--max-seconds", type=float, default=10.0)
    ap.add_argument("--no-restart", action="store_true")
    args = ap.parse_args()

    x = trim(decode(args.clip), args.max_seconds)
    peak = np.abs(x).max() or 1.0
    x = x / peak * 0.9
    VOICES.mkdir(exist_ok=True)
    wav = VOICES / f"{args.name}.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes((x * 32767).astype(np.int16).tobytes())

    pcm16k = (soxr.resample(x, 24000, 16000) * 32767).astype(np.int16).tobytes()
    text = httpx.post(os.environ.get("VH_STT_URL", "http://127.0.0.1:4230") + "/transcribe", content=pcm16k, timeout=60).json()["text"]
    (VOICES / f"{args.name}.txt").write_text(text + "\n")
    for stale in (VOICES / f"{args.name}.pt",):
        stale.unlink(missing_ok=True)
    print(f"{wav}: {len(x) / 24000:.1f}s\ntranscript: {text!r}")

    if not args.no_restart:
        subprocess.run(["docker", "compose", "-f", str(ROOT / "services/compose.yaml"), "restart", "omnivoice"], check=True)
        print("restarted omnivoice; the voice appears as omnivoice|clone:" + args.name + " once it is healthy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
