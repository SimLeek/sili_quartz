"""Hardware rules.

Half precision only on GPUs with fast half-precision math (compute capability 7.0 and up: tensor
cores, e.g. the RTX 2060). Below that (the Tesla P40, 6.1) fp16 runs at a small fraction of fp32's
rate, so those GPUs always run fp32 (user rule, 2026-12-09: never fp16 on the P40).
"""

from __future__ import annotations

import torch

HALF_MIN_CAPABILITY = (7, 0)


def half_ok(device) -> bool:
    d = torch.device(device)
    return d.type == "cuda" and torch.cuda.get_device_capability(d) >= HALF_MIN_CAPABILITY


def fastest_dtype(device) -> torch.dtype:
    """fp16 where it is fast, else fp32."""
    return torch.float16 if half_ok(device) else torch.float32


def check_dtype(device, dtype: torch.dtype) -> torch.dtype:
    """Refuse half precision on a GPU without fast half-precision math."""
    d = torch.device(device)
    if dtype in (torch.float16, torch.bfloat16) and d.type == "cuda" and not half_ok(d):
        raise ValueError(f"{dtype} on {torch.cuda.get_device_name(d)} (compute capability "
                         f"{torch.cuda.get_device_capability(d)}): half precision is slow there, use float32")
    return dtype
