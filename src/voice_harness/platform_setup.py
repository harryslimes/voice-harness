"""Setting a machine up: what it is, which models suit it, how to run them, and the choices.

One module behind both ``voice-harness setup`` (the CLI, which installs and starts
things) and the Setup section of /manage (which shows the same plan and saves the
default choices). Builds and service starts stay in the CLI: a first build pulls a
multi-GB image and takes minutes, and starting Docker containers is root-equivalent,
so a web page should not be able to do it.

Platforms:
  nvidia  Linux + NVIDIA GPU + Docker with the NVIDIA runtime (services/compose.yaml)
  mac     Apple Silicon, native MLX / Core ML services under launchd (scripts/mac.sh)
  cpu     anything else: Parakeet (ONNX) and Kokoro run on the CPU via uv, no Docker

Choices live in state/setup.json and apply when the server starts (apply_choices);
environment variables (VH_STT_MODELS, VH_STT_DEFAULT, VH_TTS_DEFAULT,
VOICE_HARNESS_SMART_TURN) still win.
"""

from __future__ import annotations

import hmac
import json
import os
import platform
import secrets
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

STATE = Path(os.environ.get("VH_STATE_DIR", "state"))
CHOICES_FILE = STATE / "setup.json"
TOKEN_FILE = STATE / "admin-token"
PLATFORMS = ("nvidia", "mac", "cpu")

# CPU path: the same plain-uv commands scripts/mac.sh uses for these two (nothing Mac-specific)
_UV = "uv run --no-project --python 3.12"
_WEB = '--with fastapi --with "uvicorn[standard]"'
CPU_COMMANDS = {
    "stt": f"LISTEN_PORT=4224 {_UV} --with onnx-asr[cpu,hub]==0.12.0 --with numpy {_WEB} python services/stt/server.py",
    "tts": f"LISTEN_PORT=4225 {_UV} --with kokoro==0.9.4 --with soundfile --with numpy {_WEB} python services/tts/server.py",
}


@dataclass(frozen=True)
class Run:
    """How a component runs on one platform."""

    service: str  # compose service (nvidia), scripts/mac.sh service (mac), CPU_COMMANDS key (cpu); "" = built in
    port: int | None = None
    recommended: bool = False
    needs: str = ""  # an external tool it needs, shown as a hint


@dataclass(frozen=True)
class Component:
    kind: str  # "stt" | "tts" | "turn"
    id: str  # STT model id / TTS backend name / turn variant
    name: str
    notes: str
    download: str  # approximate download
    runs: dict[str, Run] = field(default_factory=dict)
    advanced: bool = False  # needs your own voice clips, or a licence to check


FLUID = "FluidAudio's CLI at ~/.local/bin/fluidaudiocli (github.com/FluidInference/FluidAudio)"

CATALOG: list[Component] = [
    Component("stt", "cohere-2", "Cohere Transcribe 2 (2B)",
              "Most accurate here: about a quarter fewer word errors than Parakeet; English, verbatim.",
              "4 GB", {"nvidia": Run("stt-cohere", 4230, True), "mac": Run("stt-cohere", 4231, True)}),
    Component("stt", "cohere-2-4bit", "Cohere Transcribe 2, 4-bit (MLX)",
              "Smaller and slower than bf16 on a Mac; for machines short of memory.",
              "1.5 GB", {"mac": Run("stt-cohere-4bit", 4232)}),
    Component("stt", "parakeet-v2-coreml", "Parakeet TDT 0.6B v2 (Core ML)",
              "Runs on the Neural Engine: fast, leaves the GPU free.",
              "0.6 GB", {"mac": Run("stt-fluidaudio", 4233, True, needs=FLUID)}),
    Component("stt", "parakeet-v2", "Parakeet TDT 0.6B v2 (ONNX, CPU)",
              "Fast on a CPU; the fallback everywhere.",
              "0.7 GB", {"nvidia": Run("stt", 4224, True), "mac": Run("stt-onnx", 4224, True),
                         "cpu": Run("stt", 4224, True)}),
    Component("tts", "kokoro", "Kokoro 82M",
              "Small, quick, 22 built-in voices; the default voice.",
              "0.4 GB", {"nvidia": Run("tts", 4225, True), "mac": Run("tts-kokoro", 4225, True),
                         "cpu": Run("tts", 4225, True)}),
    Component("tts", "omnivoice", "OmniVoice",
              "Natural voices: designed from a description, or cloned from your own 3-10 s clip.",
              "2.5 GB", {"nvidia": Run("omnivoice", 4226, True), "mac": Run("omnivoice", 4226, True)}),
    Component("tts", "voxcpm2", "VoxCPM2 (2B)",
              "48 kHz, streaming, cloning; slower than real time on a GB10. Needs your own voice clip.",
              "5 GB", {"nvidia": Run("voxcpm2", 4227)}, advanced=True),
    Component("tts", "breeze", "Breeze TTS 2 (3.5B, 4-bit)",
              "Streaming cloning. Weights and output are research / non-commercial only. Needs your own clip.",
              "7 GB", {"nvidia": Run("breeze", 4228)}, advanced=True),
    Component("turn", "fp32", "Smart Turn v3.2, full precision",
              "Decides when you have finished a sentence; the most accurate build (downloaded once).",
              "35 MB", {p: Run("", recommended=True) for p in PLATFORMS}),
    Component("turn", "int8", "Smart Turn v3.2, int8",
              "Bundled with Pipecat, nothing to download; slightly less accurate.",
              "none", {p: Run("") for p in PLATFORMS}),
]
BY_ID = {(c.kind, c.id): c for c in CATALOG}


# -- detection ----------------------------------------------------------------------------


def _run(argv: list[str], timeout: float = 5.0) -> tuple[int, str]:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
        return p.returncode, (p.stdout or p.stderr).strip()
    except (OSError, subprocess.SubprocessError) as e:
        return -1, str(e)


def _ram_gb() -> float | None:
    try:
        if platform.system() == "Darwin":
            code, out = _run(["sysctl", "-n", "hw.memsize"])
            return round(int(out) / 2**30, 1) if code == 0 else None
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 2**20, 1)
    except (OSError, ValueError):
        pass
    return None


def detect() -> dict:
    """What this machine is, and which platform plan suits it."""
    system, arch = platform.system(), platform.machine().lower()
    info: dict = {"os": system, "arch": arch, "ram_gb": _ram_gb(), "gpu": None,
                  "docker": {"present": False, "nvidia_runtime": False, "problem": None},
                  "uv": bool(shutil.which("uv")), "notes": []}
    apple = system == "Darwin" and arch == "arm64"
    if apple:
        info["gpu"] = {"name": "Apple Silicon (unified memory)", "memory_gb": info["ram_gb"], "unified": True}
        info["fluidaudio"] = Path("~/.local/bin/fluidaudiocli").expanduser().exists() or bool(
            os.environ.get("FLUIDAUDIO_CLI") and Path(os.environ["FLUIDAUDIO_CLI"]).exists())
    elif shutil.which("nvidia-smi"):
        code, out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
        if code == 0 and out:
            name, mem, driver = ([p.strip() for p in out.splitlines()[0].split(",")] + ["", "", ""])[:3]
            unified = not mem.replace(".", "").isdigit()  # GB10 and other unified-memory parts report [N/A]
            info["gpu"] = {"name": name, "driver": driver, "unified": unified,
                           "memory_gb": info["ram_gb"] if unified else round(float(mem) / 1024, 1)}
    if system != "Darwin" and shutil.which("docker"):
        info["docker"]["present"] = True
        code, out = _run(["docker", "info"], timeout=10)
        if code != 0 or "Server Version" not in out:
            info["docker"]["problem"] = ("Docker is installed but not usable by this user (add yourself to the "
                                         "docker group, or start the daemon): " + out[-200:])
        else:
            # GPU access: the nvidia runtime, or CDI devices (the GB10 has only the latter)
            runtimes = next((ln for ln in out.splitlines() if ln.strip().startswith("Runtimes:")), "")
            info["docker"]["nvidia_runtime"] = "nvidia" in runtimes or "cdi: nvidia.com/gpu" in out
    if apple:
        info["platform"] = "mac"
    elif info["gpu"] and info["docker"]["nvidia_runtime"]:
        info["platform"] = "nvidia"
        if "GB10" not in (info["gpu"]["name"] or ""):
            info["notes"].append("The model containers are built and tested on a GB10 (CUDA 13); other NVIDIA "
                                 "GPUs should work but are untested.")
    else:
        info["platform"] = "cpu"
        if info["gpu"] and not info["docker"]["present"]:
            info["notes"].append("An NVIDIA GPU was found but no Docker: install Docker and the NVIDIA "
                                 "Container Toolkit to use it (otherwise everything runs on the CPU).")
        elif info["gpu"] and not info["docker"]["nvidia_runtime"]:
            info["notes"].append("An NVIDIA GPU was found but Docker has no NVIDIA runtime: install the NVIDIA "
                                 "Container Toolkit to use it.")
        if system == "Darwin":
            info["notes"].append("An Intel Mac: the MLX services need Apple Silicon, so this is the CPU plan.")
    if not info["uv"]:
        info["notes"].append("uv is not on PATH: install it from https://docs.astral.sh/uv/ first.")
    return info


# -- plan -----------------------------------------------------------------------------------


def components(plat: str) -> list[dict]:
    """The catalog as it applies to ``plat``: which suit it, which are recommended."""
    out = []
    for c in CATALOG:
        r = c.runs.get(plat)
        out.append({"kind": c.kind, "id": c.id, "name": c.name, "notes": c.notes, "download": c.download,
                    "suits": r is not None, "recommended": bool(r and r.recommended and not c.advanced),
                    "advanced": c.advanced, "service": r.service if r else None,
                    "port": r.port if r else None, "needs": r.needs if r else ""})
    return out


def recommended(plat: str, kind: str) -> list[str]:
    return [c.id for c in CATALOG if c.kind == kind and (r := c.runs.get(plat)) and r.recommended and not c.advanced]


def commands(plat: str, ids: list[str] | None = None) -> list[str]:
    """Shell commands that install and start ``ids`` (default: the recommended set) on ``plat``."""
    want = [c for c in CATALOG if c.kind in ("stt", "tts") and plat in c.runs
            and (c.id in ids if ids is not None else c.runs[plat].recommended and not c.advanced)]
    services = [c.runs[plat].service for c in want]
    if plat == "nvidia":
        return ["uv sync", "docker compose -f services/compose.yaml up -d --build " + " ".join(services),
                "uv run voice-harness setup --fetch", "./scripts/serve.sh --agent fake"]
    if plat == "mac":
        return ["uv sync", "scripts/mac.sh install", "scripts/mac.sh status"]
    return ["uv sync", *[f"{CPU_COMMANDS[s]} &" for s in services], "uv run voice-harness setup --fetch",
            "./scripts/serve.sh --agent fake"]


# -- choices --------------------------------------------------------------------------------

CHOICE_ENV = {"stt_default": "VH_STT_DEFAULT", "stt_models": "VH_STT_MODELS", "tts_default": "VH_TTS_DEFAULT",
              "smart_turn": "VOICE_HARNESS_SMART_TURN"}


def default_choices(plat: str) -> dict:
    stt = recommended(plat, "stt")
    return {"platform": plat, "stt_models": stt, "stt_default": stt[0] if stt else "parakeet-v2",
            "tts_default": "kokoro|af_heart", "smart_turn": "fp32"}


def load_choices(path: Path | None = None) -> dict | None:
    try:
        return json.loads((path or CHOICES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def validate_choices(c: dict) -> dict:
    """Only catalog ids and fixed values; raises ValueError otherwise."""
    plat = c.get("platform")
    if plat not in PLATFORMS:
        raise ValueError(f"platform must be one of {', '.join(PLATFORMS)}")
    stt = c.get("stt_models")
    if not isinstance(stt, list) or not stt:
        raise ValueError("stt_models must be a non-empty list")
    for mid in stt:
        comp = BY_ID.get(("stt", mid))
        if comp is None or plat not in comp.runs:
            raise ValueError(f"speech-to-text model {mid!r} does not run on {plat}")
    if c.get("stt_default") not in stt:
        raise ValueError("stt_default must be one of the chosen stt_models")
    tts = c.get("tts_default")
    if not isinstance(tts, str) or "|" not in tts or len(tts) > 200:
        raise ValueError("tts_default must be a voice id like kokoro|af_heart")
    comp = BY_ID.get(("tts", tts.split("|", 1)[0]))
    if comp is None or plat not in comp.runs:
        raise ValueError(f"voice engine {tts.split('|', 1)[0]!r} does not run on {plat}")
    if c.get("smart_turn") not in ("fp32", "int8"):
        raise ValueError("smart_turn must be fp32 or int8")
    return {k: c[k] for k in ("platform", "stt_models", "stt_default", "tts_default", "smart_turn")}


def save_choices(c: dict, path: Path | None = None) -> dict:
    c = validate_choices(c)
    p = path or CHOICES_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return c


def choices_env(c: dict) -> dict[str, str]:
    """The environment variables a choice set stands for."""
    plat = c["platform"]
    urls = ",".join(f"{m}=http://127.0.0.1:{BY_ID[('stt', m)].runs[plat].port}" for m in c["stt_models"])
    return {"VH_STT_MODELS": urls, "VH_STT_DEFAULT": c["stt_default"], "VH_TTS_DEFAULT": c["tts_default"],
            "VOICE_HARNESS_SMART_TURN": "cpu" if c["smart_turn"] == "int8" else "fp32"}


def apply_choices(env=None, path: Path | None = None) -> dict[str, str]:
    """Fill ``env`` (os.environ) from state/setup.json where it doesn't already say.
    Returns what was set. An invalid file is ignored (the server still starts)."""
    env = os.environ if env is None else env
    c = load_choices(path)
    if not c:
        return {}
    try:
        values = choices_env(validate_choices(c))
    except (ValueError, KeyError):
        return {}
    applied = {k: v for k, v in values.items() if not env.get(k)}
    env.update(applied)
    return applied


def overridden(env=None) -> list[str]:
    """Choice variables the environment sets itself (they beat setup.json)."""
    env = os.environ if env is None else env
    return [v for v in CHOICE_ENV.values() if env.get(v) and env.get(v) != _APPLIED.get(v)]


_APPLIED: dict[str, str] = {}


def apply_at_start() -> None:
    _APPLIED.update(apply_choices())


# -- admin token ----------------------------------------------------------------------------


def admin_token(path: Path | None = None) -> str:
    """The token setup changes need; made on first use (0600, next to the choices)."""
    p = path or TOKEN_FILE
    try:
        tok = p.read_text().strip()
        if tok:
            return tok
    except OSError:
        pass
    p.parent.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_urlsafe(24)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(tok + "\n")
    return tok


def token_ok(header: str, path: Path | None = None) -> bool:
    given = header.removeprefix("Bearer ").strip() if header.startswith("Bearer ") else ""
    return bool(given) and hmac.compare_digest(given.encode(), admin_token(path).encode())


# -- CLI ------------------------------------------------------------------------------------

KIND_TITLES = {"stt": "Speech to text", "tts": "Voices (text to speech)", "turn": "Turn taking"}


def report(info: dict) -> str:
    plat = info["platform"]
    gpu = info["gpu"]
    lines = [f"This machine: {info['os']} {info['arch']}, {info['ram_gb'] or '?'} GB RAM"
             + (f", {gpu['name']}" if gpu else ", no GPU found"),
             f"Plan: {plat}  ({ {'nvidia': 'Docker model containers on the NVIDIA GPU', 'mac': 'native MLX / Core ML services', 'cpu': 'Parakeet and Kokoro on the CPU, no Docker'}[plat] })"]
    lines += [f"  note: {n}" for n in info["notes"]]
    for kind, title in KIND_TITLES.items():
        lines.append(f"\n{title}:")
        for c in components(plat):
            if c["kind"] != kind or not c["suits"]:
                continue
            tag = "recommended" if c["recommended"] else ("advanced" if c["advanced"] else "optional")
            lines.append(f"  [{tag:11}] {c['name']} ({c['download']}): {c['notes']}")
            if c["needs"]:
                lines.append(f"                needs {c['needs']}")
    lines.append("\nTo install and start the recommended set (from the repo root):")
    lines += [f"  {cmd}" for cmd in commands(plat)]
    lines.append("\nThen open http://localhost:8770/manage: preview voices, test the microphone, choose defaults."
                 "\nBrowsers allow the microphone only on https:// or http://localhost."
                 + ("\nFirst build: one shared ~20 GB NVIDIA PyTorch image plus the model weights (10-30 min)."
                    if plat == "nvidia" else "\nModel weights download on first start (a few GB)."))
    return "\n".join(lines)


def fetch_turn_model() -> str:
    from voice_harness.core.models import SMART_TURN_V3_2, fetch

    return str(fetch(SMART_TURN_V3_2))


def cli(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(prog="voice-harness setup",
                                 description="Detect this machine, recommend models, and set them up.")
    ap.add_argument("--json", action="store_true", help="print the detection and plan as JSON")
    ap.add_argument("--platform", choices=PLATFORMS, help="plan for this platform instead of the detected one")
    ap.add_argument("--fetch", action="store_true", help="download the Smart Turn model now (else on first use)")
    ap.add_argument("--apply", action="store_true", help="run the install commands for the recommended set")
    ap.add_argument("--yes", action="store_true", help="with --apply: don't ask first")
    ap.add_argument("--token", action="store_true", help="print the admin token /manage asks for to save choices")
    a = ap.parse_args(argv)
    info = detect()
    if a.platform:
        info["platform"] = a.platform
    plat = info["platform"]
    if a.token:
        print(admin_token())
        return 0
    if a.json:
        print(json.dumps({"machine": info, "components": components(plat), "commands": commands(plat),
                          "choices": load_choices()}, indent=2))
        return 0
    print(report(info))
    if a.fetch:
        print(f"\nSmart Turn model: {fetch_turn_model()}")
    if load_choices() is None:
        save_choices(default_choices(plat))
        print(f"\nSaved the recommended defaults to {CHOICES_FILE} (change them on /manage).")
    if not a.apply:
        return 0
    if plat == "cpu":
        print("\nThe CPU services run in the foreground: start each command above in its own terminal"
              " (or as a service), then the server.")
        return 0
    steps = [c for c in commands(plat) if "serve.sh" not in c and "setup --fetch" not in c]
    if not a.yes:
        reply = input("\nRun these now?\n  " + "\n  ".join(steps) + "\n[y/N] ")
        if reply.strip().lower() not in ("y", "yes"):
            return 1
    for step in steps:
        print(f"\n$ {step}", flush=True)
        if subprocess.run(step.split(), check=False).returncode != 0:
            print(f"failed: {step}", file=sys.stderr)
            return 1
    print(f"\nSmart Turn model: {fetch_turn_model()}")
    print("\nDone. Start the server: ./scripts/serve.sh --agent fake  (or --agent openai with local.env)")
    return 0
