"""Standalone PG-19 prep script. Equivalent to `bookinator tokenize`.

Usage:
    uv run python scripts/prepare_pg19.py [--vocab-size 32768] [--bpe-sample-frac 0.05] [--force]
"""
from __future__ import annotations

import argparse

from bookinator.prepare import prepare


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--bpe-sample-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    prepare(
        data_dir=args.data_dir,
        vocab_size=args.vocab_size,
        bpe_sample_frac=args.bpe_sample_frac,
        seed=args.seed,
        force=args.force,
    )


if __name__ == "__main__":
    main()
