#!/usr/bin/env bash
# Export QVAC TranscribePsy2-0.6B (verbatim mode) to ONNX for the stt service:
# models/stt/transcribepsy2-0.6b/{encoder-model.onnx,.data,decoder_joint-model.onnx,vocab.txt,config.json}
#
# It ships only as a NeMo checkpoint; this runs NeMo once in the PyTorch base image
# (GPU not needed) and exports the same way onnx-asr exports Parakeet v3. Pinned:
# repo commit, checkpoint sha256 and nemo_toolkit version. Scratch (NeMo venv, the
# .nemo) goes in WORK (default: a temp dir; ~6 GB), the result in models/stt/.
#   WORK=/big/disk/dir scripts/export_transcribepsy2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
REV=262713ce81f8284619a16847a53c98554b07ee4c
NEMO_SHA=d6cf872099bfaab732c62c071d8efcda275ce46819d5a8e9c6c5f5030491bccc
LOADER_SHA=c58835fe2caad9347c3c1244722c68b14a14c355b113ab29192f034865e68a9a
IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
WORK=${WORK:-$(mktemp -d)}
OUT=$PWD/models/stt/transcribepsy2-0.6b
mkdir -p "$WORK/psy2" "$OUT"
base=https://huggingface.co/qvac/TranscribePsy2-0.6B/resolve/$REV
[ -f "$WORK/psy2/TranscribePsy2-0.6B.nemo" ] || curl -fL -o "$WORK/psy2/TranscribePsy2-0.6B.nemo" "$base/TranscribePsy2-0.6B.nemo"
curl -fsSL -o "$WORK/psy2/transcribepsy2.py" "$base/transcribepsy2.py"
echo "$NEMO_SHA  $WORK/psy2/TranscribePsy2-0.6B.nemo" | sha256sum -c -
echo "$LOADER_SHA  $WORK/psy2/transcribepsy2.py" | sha256sum -c -

cat > "$WORK/export.py" <<'PY'
import json, os, sys
from pathlib import Path
import onnx
sys.path.insert(0, "/work/psy2")
import transcribepsy2  # the maker's loader: verbatim mode, clean-mode weights left out

tmp, out = Path("/work/raw"), Path("/out")
tmp.mkdir(exist_ok=True)
model = transcribepsy2.load("/work/psy2/TranscribePsy2-0.6B.nemo", map_location="cpu")
model.export(str(tmp / "model.onnx"))  # -> encoder-model.onnx + decoder_joint-model.onnx
enc = onnx.load(str(tmp / "encoder-model.onnx"), load_external_data=True)
onnx.save_model(enc, str(out / "encoder-model.onnx"), save_as_external_data=True,
                all_tensors_to_one_file=True, location="encoder-model.onnx.data", size_threshold=1024)
os.replace(tmp / "decoder_joint-model.onnx", out / "decoder_joint-model.onnx")
with (out / "vocab.txt").open("w") as f:
    for i, tok in enumerate([*model.tokenizer.vocab, "<blk>"]):
        f.write(f"{tok} {i}\n")
json.dump({"model_type": "nemo-conformer-tdt", "features_size": int(model.cfg.preprocessor.features),
           "subsampling_factor": int(model.cfg.encoder.subsampling_factor), "max_tokens_per_step": 10},
          (out / "config.json").open("w"), indent=2)
print("exported to", out)
PY

docker run --rm -v "$WORK:/work" -v "$OUT:/out" -e PIP_CACHE_DIR=/work/pipcache "$IMAGE" bash -c "
  set -e
  [ -x /work/venv/bin/python ] || python -m venv --system-site-packages /work/venv
  /work/venv/bin/pip install -q 'nemo_toolkit[asr]==2.7.2' onnx
  rm -rf /work/raw && /work/venv/bin/python /work/export.py
  chown -R $(id -u):$(id -g) /out && chmod 644 /out/*"
echo "Done. Use it: STT_MODEL=transcribepsy2-0.6b docker compose -f services/compose.yaml up -d stt"
