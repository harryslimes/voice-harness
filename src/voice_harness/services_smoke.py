"""Smoke check for the local STT/TTS services: Kokoro -> Parakeet round trip.

    uv run python -m voice_harness.services_smoke [--stt URL] [--tts URL]

Exits non-zero if either service is down or the round trip loses words.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time

import httpx
import numpy as np

SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Please open the config file and check the port number.",
    "I think we should run the tests again before we merge.",
]


def resample_24k_to_16k(pcm16: bytes) -> bytes:
    x = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
    n_out = int(len(x) * 16000 / 24000)
    y = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x)
    return np.clip(y, -32768, 32767).astype(np.int16).tobytes()


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stt", default=os.environ.get("VH_STT_URL", "http://127.0.0.1:4230"))
    ap.add_argument("--tts", default="http://127.0.0.1:4225")
    args = ap.parse_args()
    ok = True
    with httpx.Client(timeout=60) as c:
        for name, url in (("stt", args.stt), ("tts", args.tts)):
            r = c.get(f"{url}/health")
            print(f"{name} health: {r.status_code} {r.text}")
            ok &= r.status_code == 200
        if not ok:
            return 1
        for text in SENTENCES:
            t0 = time.perf_counter()
            r = c.post(f"{args.tts}/synthesize", json={"text": text})
            r.raise_for_status()
            tts_ms = (time.perf_counter() - t0) * 1000
            audio_s = len(r.content) / 2 / 24000
            pcm16k = resample_24k_to_16k(r.content)
            t0 = time.perf_counter()
            s = c.post(f"{args.stt}/transcribe", content=pcm16k)
            s.raise_for_status()
            stt_ms = (time.perf_counter() - t0) * 1000
            got = s.json()["text"]
            want_w, got_w = words(text), words(got)
            match = sum(1 for w in want_w if w in got_w) / len(want_w)
            print(
                f"audio {audio_s:4.1f}s | tts {tts_ms:6.0f} ms (infer {r.headers['X-Infer-Ms']}) "
                f"| stt {stt_ms:5.0f} ms (infer {s.json()['infer_ms']}) | words {match:4.0%} | {got!r}"
            )
            ok &= match >= 0.9
    print("SMOKE OK" if ok else "SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
