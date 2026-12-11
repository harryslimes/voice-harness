"""Generate OmniVoice comparison samples (run inside the OmniVoice image).

    docker run --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -v voice-harness_hf-cache:/root/.cache/huggingface -e HF_HOME=/root/.cache/huggingface \
      -v $PWD/voices:/voices:ro -v $PWD/samples:/samples -v $PWD/scripts:/scripts:ro \
      --entrypoint python3 voice-harness/omnivoice-tts:local /scripts/voice_samples.py

Writes /samples/<config>/<n>.wav plus /samples/index.json; the voice server
shows them at /samples.
"""

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from omnivoice import OmniVoice
from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

REVISION = "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1"
TEXTS = [
    "Sure, I can help with that.",
    "The build failed because the payment service tests timed out after thirty seconds.",
    "Honestly, I think you should take a break and come back to it tomorrow morning.",
]
OUT = Path("/samples")
REF = (Path("/voices/her.txt").read_text().strip(), Path("/voices/her_full.txt").read_text().strip())


def run(model, key, label, steps, **kw):
    d = OUT / key
    d.mkdir(parents=True, exist_ok=True)
    denoise = kw.pop("denoise", True)
    t0 = time.perf_counter()
    for i, t in enumerate(TEXTS):
        a = model.generate(text=t, generation_config=OmniVoiceGenerationConfig(num_step=steps, denoise=denoise), **kw)[0]
        sf.write(d / f"{i}.wav", np.asarray(a, np.float32), 24000)
    ms = (time.perf_counter() - t0) / len(TEXTS) * 1000
    print(f"{key:28s} {ms:6.0f} ms/sentence", flush=True)
    return {"key": key, "label": label, "ms": round(ms)}


def main():
    entries = []
    for dname, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32)):
        m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", revision=REVISION, device_map="cuda:0", dtype=dtype)
        her = m.create_voice_clone_prompt(ref_audio="/voices/her.wav", ref_text=REF[0])
        entries.append(run(m, f"{dname}_her_32", f"her, {dname}, 32 steps", 32, voice_clone_prompt=her))
        if dname == "fp16":
            full = m.create_voice_clone_prompt(ref_audio="/voices/her_full.wav", ref_text=REF[1])
            entries.append(run(m, "fp16_her_64", "her, fp16, 64 steps", 64, voice_clone_prompt=her))
            entries.append(run(m, "fp16_her_nodenoise_32", "her, fp16, 32 steps, denoise off", 32,
                               voice_clone_prompt=her, denoise=False))
            entries.append(run(m, "fp16_herfull_32", "her_full (15 s ref), fp16, 32 steps", 32, voice_clone_prompt=full))
            entries.append(run(m, "fp16_design_32", "designed: female, American (no clone), 32 steps", 32,
                               instruct="female, american accent"))
        del m
        torch.cuda.empty_cache()
    (OUT / "index.json").write_text(json.dumps({"texts": TEXTS, "configs": entries}, indent=2))


if __name__ == "__main__":
    main()
