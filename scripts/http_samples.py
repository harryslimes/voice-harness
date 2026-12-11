"""Generate listening samples from the running TTS services, grouped by model.

    uv run python scripts/http_samples.py [--only kokoro,omnivoice,voxcpm2,voxcpm15,reference]

Calls each service over HTTP exactly as the live pipeline does, so the samples
sound like a real session. Writes samples/<key>/<n>.wav and merges entries
({key, model, label, ms}) into samples/index.json; the voice server shows them
at /samples with one collapsible section per model. Services that are down are
skipped. Entries from earlier runs (scripts/voice_samples.py) are kept.
"""

import argparse
import json
import time
import wave
from pathlib import Path

import httpx
import numpy as np

OUT = Path("samples")
VOICES = Path("voices")
TEXTS = [
    "Sure, I can help with that.",
    "The build failed because the payment service tests timed out after thirty seconds.",
    "Honestly, I think you should take a break and come back to it tomorrow morning.",
    "Oh wow, that's brilliant news! I'm really happy for you, you've worked so hard for this.",
]
KOKORO = "http://127.0.0.1:4225"
OMNIVOICE = "http://127.0.0.1:4226"
VOXCPM2 = "http://127.0.0.1:4227"
VOXCPM15 = "http://127.0.0.1:8999"

# (group, model heading, key, label, url, kind, voice_id, extra body)
KOKORO_VOICES = ["af_heart", "af_bella", "af_nicole", "bf_emma", "am_michael", "bm_george"]


def plan() -> list[tuple]:
    p = []
    for v in KOKORO_VOICES:
        p.append(("kokoro", "Kokoro 82M", f"kokoro_{v}", f"Kokoro · {v} (speed 1.2, as live)",
                  KOKORO, "synthesize", v, {"speed": 1.2}))
    for v, label in [
        ("clone:her", "Cloned her · 16 steps (live default)"),
        ("clone:her@32", "Cloned her · 32 steps"),
        ("clone:her_full", "Cloned her_full (15 s clip) · 16 steps"),
        ("clone:her_full@32", "Cloned her_full (15 s clip) · 32 steps"),
        ("clone:her_enh", "Cloned her, restored clip (resemble-enhance, λ 0.9) · 16 steps"),
        ("clone:her_enh@32", "Cloned her, restored clip (resemble-enhance) · 32 steps"),
        ("clone:her_sr", "Cloned her, upscaled clip (AudioSR) · 16 steps"),
        ("clone:her_sr@32", "Cloned her, upscaled clip (AudioSR) · 32 steps"),
        ("clone:her_soft", "Cloned her, gently restored clip (resemble-enhance, λ 0.5) · 16 steps"),
        ("clone:her_dnsr", "Cloned her, denoised + upscaled clip (resemble denoise → AudioSR) · 16 steps"),
        ("design:female, american accent", "Designed · female, American"),
        ("design:female, low pitch, british accent", "Designed · female, low, British"),
        ("design:male, american accent", "Designed · male, American"),
        ("design:male, low pitch, british accent", "Designed · male, low, British"),
    ]:
        key = "omni_live_" + v.replace(":", "_").replace("@", "_").replace(", ", "_").replace(" ", "_")
        p.append(("omnivoice", "OmniVoice (k2-fsa) · live service", key, f"OmniVoice · {label}",
                  OMNIVOICE, "synthesize", v, {}))
    for v, label in [
        ("clone:her", "Cloned her"),
        ("clone:her_full", "Cloned her_full (15 s clip)"),
        ("clone:her_enh", "Cloned her, restored clip (resemble-enhance)"),
        ("clone:her_sr", "Cloned her, upscaled clip (AudioSR)"),
        ("clone:her_soft", "Cloned her, gently restored clip (resemble-enhance, λ 0.5)"),
        ("clone:her_dnsr", "Cloned her, denoised + upscaled clip (resemble denoise → AudioSR)"),
        ("default", "Default voice"),
        ("design:A young woman, warm, gentle and expressive voice", "Designed · young woman, warm"),
        ("design:A woman in her thirties, calm, clear and friendly voice", "Designed · woman, calm"),
        ("design:A man in his thirties, relaxed, friendly voice", "Designed · man, relaxed"),
    ]:
        key = "voxcpm2_" + v.split(",")[0].replace(":", "_").replace(" ", "_")[:40]
        p.append(("voxcpm2", "VoxCPM2 (openbmb, 2B, 48 kHz)", key, f"VoxCPM2 · {label}",
                  VOXCPM2, "voxcpm", v, {}))
    p.append(("voxcpm15", "VoxCPM 1.5 (your LAN server)", "voxcpm15_her", "VoxCPM 1.5 · Cloned her",
              VOXCPM15, "voxcpm", "her", {}))
    # Candidate clips cut from the film (voices/samantha_NN.wav), one row per clip and model.
    for wav in sorted(VOICES.glob("samantha_*.wav")):
        n = wav.stem
        p.append(("film", "Film candidates · OmniVoice (16 steps)", f"film_omni_{n}",
                  f"OmniVoice · cloned from {n}", OMNIVOICE, "synthesize", f"clone:{n}", {}))
        p.append(("film", "Film candidates · VoxCPM2", f"film_voxcpm2_{n}",
                  f"VoxCPM2 · cloned from {n}", VOXCPM2, "voxcpm", f"clone:{n}", {}))
    return p


def write_wav(path: Path, pcm: bytes, rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def synth(c: httpx.Client, url: str, kind: str, voice: str, text: str, extra: dict) -> tuple[bytes, int]:
    if kind == "synthesize":
        r = c.post(f"{url}/synthesize", json={"text": text, "voice_id": voice, **extra})
        r.raise_for_status()
        return r.content, 24000
    with c.stream("POST", f"{url}/tts_stream", json={"text": text, "voice_id": voice, **extra}) as r:
        r.raise_for_status()
        rate = int(r.headers.get("X-Sample-Rate", "44100"))
        return b"".join(r.iter_bytes()), rate


def up(c: httpx.Client, url: str) -> bool:
    try:
        r = c.get(f"{url}/health", timeout=3)
        return r.status_code == 200 and r.json().get("ok", True) is not False
    except (httpx.HTTPError, ValueError):
        return False


def reference_entries() -> list[dict]:
    """The source clips, cut into one file each, so the clones can be compared."""
    out = []
    labels = {n.stem: f"{n.name} (cut from the film)" for n in sorted(VOICES.glob("samantha_*.wav"))}
    labels |= {"her": "her.wav (original)", "her_full": "her_full.wav (original, 15 s)",
              "her_enh": "her_enh.wav (her.wav restored with resemble-enhance)",
              "her_sr": "her_sr.wav (her.wav upscaled with AudioSR)",
              "her_soft": "her_soft.wav (her.wav gently restored, resemble-enhance λ 0.5)",
              "her_dnsr": "her_dnsr.wav (her.wav denoised, then upscaled with AudioSR)"}
    for name, desc in labels.items():
        src = VOICES / f"{name}.wav"
        if not src.exists():
            continue
        d = OUT / f"reference_{name}"
        d.mkdir(parents=True, exist_ok=True)
        with wave.open(str(src)) as w, wave.open(str(d / "0.wav"), "wb") as o:
            o.setparams(w.getparams())
            o.writeframes(w.readframes(w.getnframes()))
        model = ("Film candidates · source clips" if name.startswith("samantha_")
                 else "Reference clips (clone sources)")
        out.append({"key": f"reference_{name}", "model": model,
                    "label": f"Source clip · {desc}", "ms": None})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated groups to (re)generate")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None

    idx_path = OUT / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"configs": []}
    # Older offline runs: keep them, filed under their own heading.
    entries = {}
    for e in idx.get("configs", []):
        if e["key"] in ("kokoro_heart", "reference"):
            continue  # superseded by this script's Kokoro and reference entries
        if "model" not in e:
            e["model"] = "OmniVoice (k2-fsa) · offline precision tests"
            e["label"] = f"OmniVoice · {e['label']}"
        entries[e["key"]] = e

    if not only or "reference" in only:
        for e in reference_entries():
            entries[e["key"]] = e

    with httpx.Client(timeout=120) as c:
        alive: dict[str, bool] = {}
        for group, model, key, label, url, kind, voice, extra in plan():
            if only and group not in only:
                continue
            if url not in alive:
                alive[url] = up(c, url)
                if not alive[url]:
                    print(f"{model}: not running at {url}, skipped")
            if not alive[url]:
                continue
            d = OUT / key
            d.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            for i, text in enumerate(TEXTS):
                pcm, rate = synth(c, url, kind, voice, text, extra)
                write_wav(d / f"{i}.wav", pcm, rate)
            ms = (time.perf_counter() - t0) / len(TEXTS) * 1000
            audio = np.frombuffer(pcm, np.int16)
            print(f"{label:60s} {ms:6.0f} ms/sentence  ({rate} Hz, last {len(audio) / rate:.1f}s)")
            entries[key] = {"key": key, "model": model, "label": label, "ms": round(ms)}

    order = ["Reference", "Kokoro", "OmniVoice (k2-fsa) · live", "OmniVoice (k2-fsa) · offline",
             "VoxCPM2", "VoxCPM 1.5", "Film candidates · source", "Film candidates · Omni",
             "Film candidates · VoxCPM2"]

    def rank(e: dict) -> int:
        return next((i for i, p in enumerate(order) if e["model"].startswith(p)), len(order))

    configs = sorted(entries.values(), key=rank)  # stable: keeps plan order within a model
    idx_path.write_text(json.dumps({"texts": TEXTS, "configs": configs}, indent=2))
    print(f"{len(configs)} entries in {idx_path}")


if __name__ == "__main__":
    main()
