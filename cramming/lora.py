"""A LoRA whose strength can be changed at any time: W = W0 + s * B A.

The strength s is one number, a different number per layer, or one per row of the batch.
"""

from contextlib import contextmanager

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, layer: int, name: str):
        super().__init__()
        self.base, self.layer, self.name = base, layer, name
        d_in, d_out = base.in_features, base.out_features
        self.A = nn.Parameter(torch.randn(rank, d_in, device=base.weight.device) / d_in**0.5)
        self.B = nn.Parameter(torch.zeros(d_out, rank, device=base.weight.device))
        self.s = 1.0

    def forward(self, x):
        out = self.base(x)
        if not torch.is_tensor(self.s) and self.s == 0:
            return out
        return out + (self.s * ((x.float() @ self.A.T) @ self.B.T)).to(out.dtype)


def add_lora(model, rank=8, layers=None, targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
    """Freeze the model and wrap the chosen matrices. layers=None means every layer."""
    for p in model.parameters():
        p.requires_grad_(False)
    mods = []
    for i, block in enumerate(model.model.layers):
        if layers is not None and i not in layers:
            continue
        for parent in (block.self_attn, block.mlp):
            for name in targets:
                if hasattr(parent, name):
                    m = LoRALinear(getattr(parent, name), rank, i, name)
                    setattr(parent, name, m)
                    mods.append(m)
    return mods


@contextmanager
def strength(mods, s):
    """Set the strength: a float, or a function of the layer index. Keep backward() inside."""
    old = [m.s for m in mods]
    for m in mods:
        m.s = float(s(m.layer)) if callable(s) else float(s)
    try:
        yield
    finally:
        for m, o in zip(mods, old):
            m.s = o
