# Bookinator

From-scratch ~100M-parameter GPT-style decoder-only transformer, trained on the PG-19 Project Gutenberg book corpus, in the spirit of [nanoGPT](https://github.com/karpathy/nanoGPT). CLI emits short stories from a prompt; importable `generate()` is web-UI-ready.

## Stack

- PyTorch (model + training loop hand-written)
- HuggingFace `tokenizers` for BPE training/inference
- HuggingFace `datasets` for PG-19 loading. Uses `fla-hub/pg19`, a parquet mirror with the same schema and splits as `deepmind/pg19` (28,602 train / 50 val / 100 test). The original is script-based and `datasets>=3` no longer loads scripts.
- `typer` CLI, `uv` project tooling

## Quickstart

```bash
uv sync                          # install deps
uv run bookinator tokenize       # download PG-19, train BPE, write train.bin/val.bin (~30 min, one-time)
uv run python scripts/smoke_train.py   # tiny-model sanity check (~5 min)
uv run bookinator train --config configs/gpt_100m.yaml [--wandb]   # real run
uv run bookinator generate "The lighthouse keeper" --max-new-tokens 600
```

## Configs

- `configs/gpt_100m.yaml` — real run (n_layer=12, n_embd=768, block_size=1024, ~110M params)
- `configs/gpt_tiny.yaml` — smoke (n_layer=2, n_embd=128, block_size=128)

## Hardware

Designed for single consumer GPU, 12–16GB VRAM (3060/4070/4080+). Uses bf16 mixed precision and gradient accumulation. Older GPUs (Turing) need code changes for fp16+GradScaler.

## Wall-clock guidance

- 5B-token run: ~2 days on 4070 (12GB), ~1 day on 4080 (16GB)
- 10B tokens: roughly double
- Smaller-model fallback (~30M, n_layer=8 n_embd=512): ~6 hours, still produces recognizable English

## Web UI integration

```python
from bookinator import generate
text = generate("The old man stood at the gate", max_new_tokens=400)
```

Memoizes model + tokenizer keyed by checkpoint path — repeated calls don't reload.

## Tests

```bash
uv run pytest
```

All tests run on CPU under the tiny config in <60s.
