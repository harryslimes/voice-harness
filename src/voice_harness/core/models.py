"""Pinned model artefacts the harness runs locally.

SmartTurn: we use v3.2 (the newest release) in its full-precision build
(`smart-turn-v3.2-gpu.onnx`). Pipecat 1.18 bundles only the int8 `-cpu` build;
on the upstream benchmark the fp32 build is more accurate (93.7% vs 92.6%,
false end-of-turn rate 3.5% vs 4.7%). Despite the name it runs fine on CPU via
onnxruntime. Set VOICE_HARNESS_SMART_TURN=cpu to fall back to Pipecat's bundled
int8 model.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODELS_DIR = Path(os.environ.get("VOICE_HARNESS_MODELS", Path.home() / ".cache" / "voice-harness"))


@dataclass(frozen=True)
class PinnedFile:
    repo: str
    revision: str
    filename: str
    sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.filename}"


SMART_TURN_V3_2 = PinnedFile(
    repo="pipecat-ai/smart-turn-v3",
    revision="f766f81d3cfdf7737ac64aad813d91bbfd56bf93",
    filename="smart-turn-v3.2-gpu.onnx",
    sha256="ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(pinned: PinnedFile, models_dir: Path = MODELS_DIR) -> Path:
    """Return a local path to `pinned`, downloading and verifying it if needed."""
    dest = models_dir / pinned.filename
    if dest.exists() and _sha256(dest) == pinned.sha256:
        return dest
    models_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(pinned.url, tmp)
    got = _sha256(tmp)
    if got != pinned.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{pinned.filename}: sha256 {got} != pinned {pinned.sha256}")
    tmp.replace(dest)
    return dest


def smart_turn_model_path() -> str | None:
    """Path for LocalSmartTurnAnalyzerV3(smart_turn_model_path=...); None = Pipecat's bundled int8."""
    if os.environ.get("VOICE_HARNESS_SMART_TURN", "fp32").lower() == "cpu":
        return None
    return str(fetch(SMART_TURN_V3_2))
