from __future__ import annotations

import math
import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_lr(step: int, warmup_steps: int, max_steps: int, lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (lr - min_lr)


def count_params(model: torch.nn.Module, trainable_only: bool = True) -> int:
    return sum(
        p.numel()
        for p in model.parameters()
        if (p.requires_grad or not trainable_only)
    )


def configure_optimizers(
    model: torch.nn.Module,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float],
    device_type: str,
) -> torch.optim.Optimizer:
    """AdamW with weight decay applied only to 2D matmul weights.

    Biases, LayerNorm params, and embeddings get weight_decay=0.
    """
    decay_params, nodecay_params = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay_params if p.dim() >= 2 else nodecay_params).append(p)
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    fused_ok = device_type == "cuda" and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    extra = {"fused": True} if fused_ok else {}
    return torch.optim.AdamW(param_groups, lr=learning_rate, betas=betas, **extra)
