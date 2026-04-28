"""Memmap-backed token streams. nanoGPT-style random-window batching."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

TOKEN_DTYPE = np.uint16  # vocab < 65,536 fits in uint16


def open_memmap(path: str | Path) -> np.memmap:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `bookinator tokenize` to build it."
        )
    return np.memmap(path, dtype=TOKEN_DTYPE, mode="r")


def get_batch(
    data: np.memmap,
    batch_size: int,
    block_size: int,
    device: str,
    generator: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `batch_size` random windows of length `block_size+1`, split into x/y."""
    if generator is None:
        generator = np.random.default_rng()
    high = len(data) - block_size - 1
    if high <= 0:
        raise ValueError(f"data length {len(data)} too short for block_size {block_size}")
    starts = generator.integers(0, high, size=batch_size)
    x = np.stack([data[s : s + block_size].astype(np.int64) for s in starts])
    y = np.stack([data[s + 1 : s + 1 + block_size].astype(np.int64) for s in starts])

    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(y)
    if device.startswith("cuda"):
        x_t = x_t.pin_memory().to(device, non_blocking=True)
        y_t = y_t.pin_memory().to(device, non_blocking=True)
    else:
        x_t = x_t.to(device)
        y_t = y_t.to(device)
    return x_t, y_t


def write_tokens(path: str | Path, token_ids: np.ndarray) -> None:
    """Append token_ids (uint16) to `path` as a flat binary stream."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if token_ids.dtype != TOKEN_DTYPE:
        token_ids = token_ids.astype(TOKEN_DTYPE)
    with open(path, "ab") as f:
        token_ids.tofile(f)
