"""Cheap defenses a team could apply to embeddings before storing them.

Each takes a batch of embeddings (one row per stored text) and returns what would be stored instead.
Specs, as used on the command line:
  none         store the embeddings as they are
  noise:L      add Gaussian noise L times the size of each embedding's values (its root mean square);
               noise:1 is noise as large as the signal
  int8, int4   scalar quantization, as vector databases offer it: each dimension's range over the
               stored set is cut into 2^bits levels
  binary       keep only each value's sign (1 bit), scaled back per dimension by its mean size
"""
from __future__ import annotations

import torch

SPECS = ("none", "noise:0.1", "noise:0.25", "noise:0.5", "noise:1", "noise:2", "int8", "int4", "binary")


def apply(spec: str, emb: torch.Tensor, seed: int = 0) -> torch.Tensor:
    if spec == "none":
        return emb
    if spec.startswith("noise:"):
        return add_noise(emb, float(spec.split(":", 1)[1]), seed)
    if spec in ("int8", "int4"):
        return quantize(emb, int(spec[3:]))
    if spec == "binary":
        return binarize(emb)
    raise ValueError(f"unknown defense {spec!r}; known: {', '.join(SPECS)}")


def add_noise(emb: torch.Tensor, level: float, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(emb.shape, generator=gen, dtype=torch.float32).to(emb.device, emb.dtype)
    rms = emb.pow(2).mean(dim=1, keepdim=True).sqrt()
    return emb + noise * level * rms


def quantize(emb: torch.Tensor, bits: int) -> torch.Tensor:
    levels = 2**bits - 1
    lo, hi = emb.min(dim=0).values, emb.max(dim=0).values
    span = (hi - lo).clamp_min(1e-12)
    q = torch.round((emb - lo) / span * levels)
    return lo + q / levels * span


def binarize(emb: torch.Tensor) -> torch.Tensor:
    return torch.sign(emb) * emb.abs().mean(dim=0)
