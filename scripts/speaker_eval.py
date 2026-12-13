"""Measure speaker verification: false accepts / false rejects by window length and threshold.

    uv run python scripts/speaker_eval.py --traces ~/Projects/voice-harness/traces \\
        --tts http://127.0.0.1:8771 [--impostor-wavs voices/] [--out report.json]

Owner (genuine) speech: the microphone recordings next to realtime traces
(``traces/session-*.mic.wav``): each VAD segment whose interim transcript was usable
and that did not start while the agent was speaking. The owner is enrolled from the
oldest sessions (``--enroll-seconds`` of speech) and tested on segments from the
others, so enrolment and test come from different days.

Impostors: the server's TTS voices (Kokoro, several male and female voices; cached
under ~/.cache/voice-harness/speaker-eval/) and any real recordings of other people
given with ``--impostor-wavs`` (WAV files of any rate).

Each test segment is cut to the first W seconds of speech (W = 0.5, 0.8, 1.0, 1.5 and
the whole segment), embedded, and scored against the centroid. Prints false-accept
(impostor scored >= threshold) and false-reject (owner scored < threshold) rates per
threshold, the equal error rate, and embedding latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import httpx
import numpy as np

from voice_harness.core import speaker

CACHE = Path.home() / ".cache" / "voice-harness" / "speaker-eval"
TTS_VOICES = ["kokoro|am_michael", "kokoro|am_adam", "kokoro|bm_george", "kokoro|am_onyx",
              "kokoro|bm_lewis", "kokoro|af_heart", "kokoro|af_bella", "kokoro|bf_emma",
              "kokoro|af_nicole", "kokoro|am_eric"]
SENTENCES = [
    "Can you check whether the build finished and tell me what failed?",
    "I think we should move the meeting to Thursday afternoon instead.",
    "No, stop, that's not what I meant at all.",
    "What's the weather going to be like tomorrow morning?",
    "Okay, let's go with the second option then.",
    "Hang on a second, I need to grab something from the kitchen.",
    "Turn the volume down a bit, please.",
    "Did anyone remember to feed the cat this evening?",
    "Read me the last message again, slowly this time.",
    "Yes, that sounds right to me.",
    "Could you open the project notes and add a reminder about the deploy?",
    "Wait, wait, go back to the part about the database migration.",
]
WINDOWS = [0.5, 0.8, 1.0, 1.5, None]  # seconds of audio from segment start; None = whole segment


def read_wav(path: Path) -> np.ndarray:
    return speaker.read_wav(path.read_bytes())


def owner_segments(trace_dir: Path, min_words: int = 3) -> list[tuple[str, np.ndarray]]:
    """(session, samples) for each usable owner segment, oldest session first."""
    out = []
    for mic in sorted(trace_dir.glob("session-*.mic.wav")):
        jl = mic.with_name(mic.name.replace(".mic.wav", ".jsonl"))
        if not jl.exists():
            continue
        try:
            with wave.open(str(mic)) as w:
                if w.getframerate() != 16000:
                    continue
                audio = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32)
        except (wave.Error, EOFError):
            continue
        lines = jl.read_text().splitlines()
        try:
            end_t = json.loads(lines[-1]).get("t", 0)
        except (json.JSONDecodeError, IndexError):
            continue
        if abs(end_t - len(audio) / 16000) > 1.0:
            continue  # the mic stream had gaps: trace times don't line up with the recording
        start_state, pending = None, None
        for line in lines:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = e.get("ev")
            if ev == "vad_start":
                start_state = e.get("state")
            elif ev == "vad_stop" and start_state in ("IDLE", "LISTENING", "PROCESSING_STT"):
                t1 = e["t"]
                t0 = t1 - e.get("segment_ms", 0) / 1000
                pending = (t0 + 0.3, t1 - 0.15)  # skip most of the pre-roll and the trailing silence
            elif ev == "stt_interim" and pending is not None:
                if not e.get("filtered") and not e.get("stale") and len((e.get("text") or "").split()) >= min_words:
                    a, b = (int(x * 16000) for x in pending)
                    if 0 <= a < b <= len(audio) and b - a >= 8000:
                        out.append((mic.stem, audio[a:b]))
                pending = None
    return out


def tts_clips(base: str, voices: list[str]) -> list[tuple[str, np.ndarray]]:
    CACHE.mkdir(parents=True, exist_ok=True)
    out = []
    with httpx.Client(base_url=base, timeout=60) as c:
        for v in voices:
            for i, text in enumerate(SENTENCES):
                path = CACHE / f"{v.replace('|', '_')}_{i}.wav"
                if not path.exists():
                    r = c.post("/v1/audio/speech", json={"input": text, "voice": v, "response_format": "wav"})
                    r.raise_for_status()
                    path.write_bytes(r.content)
                x = read_wav(path)
                out.append((v, speaker.speech_only(x)))
    return out


def wav_clips(paths: list[Path], piece_s: float = 3.0) -> list[tuple[str, np.ndarray]]:
    out = []
    for p in paths:
        x = speaker.speech_only(read_wav(p))
        n = int(piece_s * 16000)
        for s in range(0, len(x) - n + 1, n):
            out.append((p.stem, x[s: s + n]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--tts", default="http://127.0.0.1:8771")
    ap.add_argument("--impostor-wavs", type=Path, nargs="*", default=[])
    ap.add_argument("--enroll-seconds", type=float, default=30.0)
    ap.add_argument("--max-test", type=int, default=400)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--chunk", type=float, default=speaker.CHUNK_S, help="enrolment chunk seconds")
    args = ap.parse_args()

    speaker.CHUNK_S = args.chunk
    enc = speaker.encoder()
    enc.load()
    segs = owner_segments(args.traces)
    sessions = sorted({s for s, _ in segs})
    enrol, used, enrolled_from = [], 0.0, set()
    for sess in sessions:
        if used >= args.enroll_seconds:
            break
        for s, x in segs:
            if s == sess:
                enrol.append(x)
                used += len(x) / 16000
        enrolled_from.add(sess)
    tests = [(s, x) for s, x in segs if s not in enrolled_from]
    rng = np.random.default_rng(0)
    if len(tests) > args.max_test:
        tests = [tests[i] for i in sorted(rng.choice(len(tests), args.max_test, replace=False))]
    prof = speaker.enroll(enrol, enc)
    print(f"owner: {len(segs)} segments in {len(sessions)} sessions; enrolled {prof.seconds:.0f} s "
          f"from {len(enrolled_from)} session(s), quality {prof.quality}; {len(tests)} test segments")

    imps = tts_clips(args.tts, TTS_VOICES) if args.tts else []
    wavs = []
    for p in args.impostor_wavs:
        wavs += sorted(p.glob("*.wav")) if p.is_dir() else [p]
    imps += wav_clips(wavs)
    print(f"impostors: {len(imps)} clips ({len({n for n, _ in imps})} voices)")

    report: dict = {"enroll_seconds": prof.seconds, "owner_tests": len(tests), "impostor_tests": len(imps),
                    "windows": {}}
    lat: dict[str, list[float]] = {}
    for w in WINDOWS:
        key = "full" if w is None else f"{w:.1f}s"

        def score(x, w=w, key=key):
            x = x if w is None else x[: int(w * 16000)]
            t = time.perf_counter()
            s = speaker.cosine(enc.embed(x), prof.centroid)
            lat.setdefault(key, []).append((time.perf_counter() - t) * 1000)
            return s

        gen = np.array([score(x) for _, x in tests])
        imp = np.array([score(x) for _, x in imps])
        by_voice = {}
        for (name, _), s in zip(imps, imp):
            by_voice.setdefault(name, []).append(float(s))
        rows = {}
        for th in np.arange(0.25, 0.71, 0.05):
            rows[f"{th:.2f}"] = {"far": float(np.mean(imp >= th)), "frr": float(np.mean(gen < th))}
        ths = np.linspace(0, 1, 1001)
        far = np.array([np.mean(imp >= t) for t in ths])
        frr = np.array([np.mean(gen < t) for t in ths])
        i = int(np.argmin(np.abs(far - frr)))
        report["windows"][key] = {
            "eer": float((far[i] + frr[i]) / 2), "eer_threshold": float(ths[i]),
            "owner_mean": float(gen.mean()), "owner_p05": float(np.percentile(gen, 5)),
            "impostor_mean": float(imp.mean()), "impostor_max": float(imp.max()),
            "impostor_p95": float(np.percentile(imp, 95)),
            "impostor_max_by_voice": {k: round(max(v), 3) for k, v in by_voice.items()},
            "rates": rows, "embed_ms_median": float(np.median(lat[key])),
            "embed_ms_p95": float(np.percentile(lat[key], 95)),
        }
        r = report["windows"][key]
        print(f"\n[{key}] EER {r['eer']:.3f} at {r['eer_threshold']:.2f}; owner mean {r['owner_mean']:.3f} "
              f"(p5 {r['owner_p05']:.3f}); impostor mean {r['impostor_mean']:.3f} (p95 {r['impostor_p95']:.3f}, "
              f"max {r['impostor_max']:.3f}); embed {r['embed_ms_median']:.1f} ms median")
        print("  th    FAR    FRR")
        for th, v in rows.items():
            print(f"  {th}  {v['far']:.3f}  {v['frr']:.3f}")
    # The realtime gate as built (core/turn.py): checks at 1.0 s, then every 0.5 s up to
    # 3.0 s, or at the segment's end if sooner; the threshold is lowered for short audio.
    from voice_harness.core.turn import GATE_FIRST_MS, GATE_LAST_MS, GATE_STEP_MS

    def gate(x, th, first_only=False):
        n = len(x) / 16000 * 1000
        checks = list(range(GATE_FIRST_MS, GATE_LAST_MS + 1, GATE_STEP_MS))
        checks = [c for c in checks if c < n] + ([n] if n < GATE_LAST_MS else [])
        if first_only:
            checks = checks[:1]
        for c in checks:
            y = x[: int(c * 16)]
            s = speaker.cosine(enc.embed(y), prof.centroid)
            if s >= speaker.effective_threshold(th, len(y) / 16000):
                return True
        return False

    report["gate"] = {}
    print("\nrealtime gate (as built): FAR = impostor segments let through, FRR = owner segments dropped")
    print("  th    turn FAR  turn FRR  barge-in(1st check) FAR  FRR")
    for th in (0.3, 0.35, 0.4, 0.45):
        far = float(np.mean([gate(x, th) for _, x in imps]))
        frr = 1 - float(np.mean([gate(x, th) for _, x in tests]))
        bfar = float(np.mean([gate(x, th, True) for _, x in imps]))
        bfrr = 1 - float(np.mean([gate(x, th, True) for _, x in tests]))
        report["gate"][f"{th:.2f}"] = {"far": far, "frr": frr, "barge_far": bfar, "barge_frr": bfrr}
        print(f"  {th:.2f}  {far:.3f}     {frr:.3f}     {bfar:.3f}                    {bfrr:.3f}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
