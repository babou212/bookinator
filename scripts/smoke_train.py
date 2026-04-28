"""End-to-end smoke test: tiny model, synthetic corpus, asserts loss drops.

Self-contained — does NOT require running `bookinator tokenize` first. Trains a
small BPE on a hardcoded literary snippet, tokenizes it, runs ~300 steps of a
2-layer model, asserts the final loss is materially lower than the initial loss,
then samples 80 tokens from the resulting checkpoint to confirm the generation
path is wired up.

Run: uv run python scripts/smoke_train.py
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from bookinator.config import Config, GPTConfig, TrainConfig
from bookinator.data import TOKEN_DTYPE, get_batch, open_memmap
from bookinator.model import GPT
from bookinator.tokenizer import EOT, decode, encode, eot_id, train_bpe
from bookinator.train import save_checkpoint
from bookinator.utils import configure_optimizers, count_params, set_seed

CORPUS = """\
The lighthouse keeper closed the heavy door against the wind. Far out at sea,
the gulls wheeled above the waves, and the old man in his small skiff bent
over the lines, listening to the rope sing. Beyond the harbour the cliffs rose
black and silent, and the lamp in the tower turned its slow eye across the
water. In the morning, when the rain had cleared, the boy ran down to the
beach with the dog. They found a piece of broken glass, smooth as a coin, and
a length of green netting. The boy looked out at the lighthouse and thought
about the keeper, who lived alone, and who, in the long winter nights, kept
the lamp burning while the rest of the village slept. He had read in a book
once that there were stars at the bottom of the sea, and he wondered if it was
true, and whether the keeper had ever seen them. The dog barked at the gulls
and ran into the surf, and the boy laughed and followed, and for a long time
the only sound was the sea and the wind and the laughter of a child.
""" * 80


def main() -> None:
    set_seed(0)
    out_dir = Path("data/smoke")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    print("[1/4] training tiny BPE")
    tok_path = out_dir / "tokenizer.json"
    tok = train_bpe([CORPUS], save_path=tok_path, vocab_size=512)
    eot = eot_id(tok)

    print("[2/4] tokenizing corpus → bin")
    ids = encode(tok, CORPUS) + [eot]
    arr = np.asarray(ids, dtype=TOKEN_DTYPE)
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    arr.tofile(train_bin)
    arr.tofile(val_bin)
    print(f"     {len(arr):,} tokens")

    print("[3/4] training 300 steps")
    mcfg = GPTConfig(n_layer=2, n_head=2, n_embd=64, block_size=64,
                     vocab_size=tok.get_vocab_size(), dropout=0.0, bias=False)
    tcfg = TrainConfig(
        train_bin=str(train_bin), val_bin=str(val_bin),
        tokenizer_path=str(tok_path),
        batch_size=16, grad_accum_steps=1,
        learning_rate=3e-3, min_lr=3e-4,
        warmup_steps=20, max_steps=300,
        eval_interval=0, ckpt_interval=0, ckpt_dir=str(out_dir),
        device="cpu", dtype="float32", compile=False, seed=0,
        log_interval=50,
    )
    cfg = Config(model=mcfg, train=tcfg)

    model = GPT(mcfg)
    print(f"     {count_params(model):,} params")
    optimizer = configure_optimizers(model, 0.0, tcfg.learning_rate, (0.9, 0.95), "cpu")
    train_data = open_memmap(train_bin)
    rng = np.random.default_rng(0)

    losses: list[float] = []
    t0 = time.time()
    for step in range(tcfg.max_steps):
        x, y = get_batch(train_data, tcfg.batch_size, mcfg.block_size, "cpu", generator=rng)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        if step % tcfg.log_interval == 0 or step == tcfg.max_steps - 1:
            print(f"     step {step:4d}  loss {loss.item():.4f}")
    dt = time.time() - t0
    initial = sum(losses[:10]) / 10
    final = sum(losses[-10:]) / 10
    print(f"     wall {dt:.1f}s  initial≈{initial:.3f}  final≈{final:.3f}")
    assert final < 0.7 * initial, (
        f"smoke failed: initial {initial:.3f} → final {final:.3f} (need <70%)"
    )

    ckpt_path = out_dir / "ckpt_smoke.pt"
    save_checkpoint(ckpt_path, model, optimizer, tcfg.max_steps - 1, cfg, best_val_loss=final)

    print("[4/4] sampling 80 tokens")
    # Use the lower-level _sample to avoid the lru_cache reload path.
    from bookinator.generate import _sample

    model.eval()
    prompt_ids = encode(tok, "The lighthouse")
    idx = torch.tensor([prompt_ids], dtype=torch.long)
    out = _sample(model, idx, max_new_tokens=80,
                  temperature=0.8, top_k=40, top_p=0.95,
                  block_size=mcfg.block_size)
    print("     →", decode(tok, out[0].tolist()))

    print("\nsmoke OK")


if __name__ == "__main__":
    sys.exit(main() or 0)
