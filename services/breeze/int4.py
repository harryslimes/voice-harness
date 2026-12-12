"""Load a pre-packed int4 (HQQ, group 64) Breeze checkpoint such as
mesmertech/Breeze-TTS-2-int4-hqq-g64 onto a loaded bf16 model.

The checkpoint stores, for each quantised nn.Linear, ``<m>.qweight`` (uint8 [N, K/2],
two 4-bit values per byte, the input layout of torch._convert_weight_to_int4pack) and
``<m>.scales_and_zeros`` (bf16 [K/64, N, 2]). Each Linear becomes an Int4Linear that
calls torch's built-in tinygemm kernel. Must run before any CUDA-graph capture.
On GB10 this takes Breeze from 1.08x to 0.44x real time at the same word accuracy.
"""

from pathlib import Path

import torch
from safetensors import safe_open

GROUP = 64


class Int4Linear(torch.nn.Module):
    def __init__(self, qweight: torch.Tensor, scales_and_zeros: torch.Tensor, k: int, n: int, device):
        super().__init__()
        self.k, self.n = k, n
        self.register_buffer("packed", torch._convert_weight_to_int4pack(qweight.to(device).contiguous(), 2))
        self.register_buffer("sz", scales_and_zeros.to(device, torch.bfloat16).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, self.k).to(torch.bfloat16).contiguous()
        return torch._weight_int4pack_mm(flat, self.packed, GROUP, self.sz).reshape(*x.shape[:-1], self.n)


def swap_int4(model: torch.nn.Module, folder: Path, device="cuda") -> int:
    swapped = 0
    with safe_open(str(folder / "model-int4.safetensors"), "pt") as f:
        for key in sorted(k for k in f.keys() if k.endswith(".qweight")):  # noqa: SIM118 (safe_open is not a dict)
            name = key.removesuffix(".qweight")
            q = f.get_tensor(key)
            n, k = q.shape[0], q.shape[1] * 2
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name)
            old = getattr(parent, child)
            if not (isinstance(old, torch.nn.Linear) and old.in_features == k and old.out_features == n):
                raise ValueError(f"{name}: checkpoint shape ({n}x{k}) does not match {old}")
            setattr(parent, child, Int4Linear(q, f.get_tensor(name + ".scales_and_zeros"), k, n, device))
            swapped += 1
    torch.cuda.empty_cache()
    return swapped
