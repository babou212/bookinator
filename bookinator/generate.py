"""Sampling. Public `generate(prompt, **opts)` is web-UI-ready."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from bookinator.config import Config, GPTConfig, TrainConfig
from bookinator.model import GPT
from bookinator.tokenizer import decode as tok_decode
from bookinator.tokenizer import encode as tok_encode
from bookinator.tokenizer import load_tokenizer


@lru_cache(maxsize=4)
def _load(checkpoint: str, device: str) -> tuple[GPT, object, GPTConfig]:
    """Load (model, tokenizer, model_cfg). Memoized by (checkpoint, device)."""
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = Config(
        model=GPTConfig(**ck["config"]["model"]),
        train=TrainConfig(**ck["config"]["train"]),
    )
    model = GPT(cfg.model).to(device)
    state = ck["model"]
    # Strip any compile prefix.
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    tok = load_tokenizer(cfg.train.tokenizer_path)
    return model, tok, cfg.model


@torch.no_grad()
def _sample(
    model: GPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    block_size: int,
) -> torch.Tensor:
    for _ in range(max_new_tokens):
        cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
        logits, _ = model(cond)            # (B, 1, V) at inference
        logits = logits[:, -1, :] / max(temperature, 1e-6)

        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")

        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1)
            cum = probs.cumsum(dim=-1)
            mask = cum > top_p
            mask[..., 0] = False  # always keep top-1
            sorted_logits[mask] = -float("inf")
            logits = torch.full_like(logits, -float("inf")).scatter(-1, sorted_idx, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx


def generate(
    prompt: str,
    *,
    checkpoint: str | Path = "checkpoints/ckpt_latest.pt",
    max_new_tokens: int = 512,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    seed: int | None = None,
    device: str | None = None,
) -> str:
    """Generate text from `prompt`. Memoizes model+tokenizer per checkpoint."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if seed is not None:
        torch.manual_seed(seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)

    model, tok, mcfg = _load(str(Path(checkpoint).resolve()), device)
    ids = tok_encode(tok, prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = _sample(model, idx, max_new_tokens, temperature, top_k, top_p, mcfg.block_size)
    return tok_decode(tok, out[0].tolist())
