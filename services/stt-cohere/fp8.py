"""FP8 (E4M3) encoder GEMMs for Cohere Transcribe 2 from the shipped fp8_scales.safetensors.

The scales file (format fast-gpu-asr.cohere-fp8-scales.v2) holds, per encoder
Linear, the calibrated max |input| (amax); "keep_layers" stay in bf16. As in
fast-gpu-asr (export/model/cohere/fp8.py): weights get per-output-channel
scales (amax / 448), activations one static per-tensor scale (amax / 448).
Here the GEMM runs as a real FP8 matmul (torch._scaled_mm, rowwise scales); if
the GPU/torch build refuses that, it falls back to the reference's simulated
quantisation (same numbers, no speed-up) and says so.

The scales are named after fast-gpu-asr's encoder, which differs from the
transformers one in two ways: q/k/v are one fused "qkv_proj" (one input scale;
here it applies to q_proj, k_proj and v_proj, which share that input), and the
conformer's pointwise convolutions are 1x1 Conv1d here (linear over channels).
"""

from __future__ import annotations

import torch
from safetensors import safe_open

FP8_MAX = 448.0
FORMAT = "fast-gpu-asr.cohere-fp8-scales.v2"


class FP8Linear(torch.nn.Module):
    def __init__(self, linear: torch.nn.Linear, input_amax: float, real: bool):
        super().__init__()
        w = linear.weight.detach().float()
        self.out_dtype = linear.weight.dtype
        w_scale = w.abs().amax(1).clamp_min(1e-12) / FP8_MAX
        self.register_buffer("weight", (w / w_scale[:, None]).to(torch.float8_e4m3fn))
        self.register_buffer("weight_scale", w_scale.view(1, -1).contiguous())  # (1, N)
        self.input_scale = max(float(input_amax), 1e-12) / FP8_MAX
        self.bias = linear.bias
        self.real = real

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        xq = (x2.float() / self.input_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        if self.real:
            a_scale = torch.full((x2.shape[0], 1), self.input_scale, device=x.device, dtype=torch.float32)
            y = torch._scaled_mm(xq, self.weight.t(), scale_a=a_scale, scale_b=self.weight_scale,
                                 bias=self.bias, out_dtype=self.out_dtype)
        else:  # simulated, as the reference does in eager PyTorch
            w = (self.weight.float() * self.weight_scale.view(-1, 1)).to(self.out_dtype)
            y = torch.nn.functional.linear((xq.float() * self.input_scale).to(self.out_dtype), w, self.bias)
        return y.reshape(*shape[:-1], y.shape[-1])


class FP8Conv1x1(torch.nn.Module):
    """A kernel-1 Conv1d over (batch, channels, time) as an FP8 linear over channels."""

    def __init__(self, conv: torch.nn.Conv1d, input_amax: float, real: bool):
        super().__init__()
        lin = torch.nn.Linear(conv.in_channels, conv.out_channels, bias=conv.bias is not None,
                              device=conv.weight.device, dtype=conv.weight.dtype)
        lin.weight = torch.nn.Parameter(conv.weight.detach()[:, :, 0])
        if conv.bias is not None:
            lin.bias = conv.bias
        self.inner = FP8Linear(lin, input_amax, real)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x.transpose(1, 2)).transpose(1, 2)


def _is_pointwise(m: torch.nn.Module) -> bool:
    return type(m) is torch.nn.Conv1d and m.kernel_size == (1,) and m.groups == 1


def _find_layers(model: torch.nn.Module) -> torch.nn.Module:
    """The encoder's layer list (scale names are relative to it: "0.feed_forward1.up_proj")."""
    for _, mod in model.named_modules():
        try:
            if type(mod.get_submodule("0.feed_forward1.up_proj")) is torch.nn.Linear:
                return mod
        except AttributeError:
            continue
    raise ValueError("no encoder layer list found")


def _targets(name: str) -> list[str]:
    if name.endswith("self_attn.qkv_proj"):
        base = name.rsplit(".", 1)[0]
        return [f"{base}.q_proj", f"{base}.k_proj", f"{base}.v_proj"]
    return [name]


def real_fp8_works(device: str = "cuda") -> bool:
    try:
        a = torch.randn(32, 64, device=device).to(torch.float8_e4m3fn)
        b = torch.randn(48, 64, device=device).to(torch.float8_e4m3fn)
        torch._scaled_mm(a, b.t(), scale_a=torch.ones(32, 1, device=device), scale_b=torch.ones(1, 48, device=device),
                         bias=torch.zeros(48, device=device, dtype=torch.bfloat16), out_dtype=torch.bfloat16)
        return True
    except (RuntimeError, NotImplementedError):
        return False


def quantize_encoder_fp8(model: torch.nn.Module, scales_path: str) -> dict:
    with safe_open(scales_path, "pt") as f:
        meta = f.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError(f"unexpected fp8 scales format {meta.get('format')!r}")
        amax = {k: float(f.get_tensor(k)) for k in f.keys()}  # noqa: SIM118 (safe_open is not a dict)
    keep = set(filter(None, meta.get("keep_layers", "").split(",")))
    root = _find_layers(model)
    gemms = {n: m for n, m in root.named_modules() if type(m) is torch.nn.Linear or _is_pointwise(m)}
    plan = {t: amax[k] for k in amax for t in _targets(k)}
    if set(plan) | keep != set(gemms) or set(plan) & keep:
        missing = sorted(set(gemms) - set(plan) - keep)[:3]
        extra = sorted((set(plan) | keep) - set(gemms))[:3]
        raise ValueError(f"fp8 scales do not match the encoder: missing {missing}, unexpected {extra}")
    real = real_fp8_works(str(next(model.parameters()).device))
    for name, a in sorted(plan.items()):
        parent, _, attr = name.rpartition(".")
        m = gemms[name]
        new = FP8Linear(m, a, real) if type(m) is torch.nn.Linear else FP8Conv1x1(m, a, real)
        setattr(root.get_submodule(parent), attr, new)
    return {"fp8_gemms": len(plan), "bf16_kept": len(keep), "fp8_gemm": "real" if real else "simulated"}
