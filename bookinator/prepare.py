"""PG-19 download, BPE training, and token-stream tokenization to memmap bins."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

from bookinator.data import TOKEN_DTYPE
from bookinator.tokenizer import encode, eot_id, load_tokenizer, train_bpe

# `deepmind/pg19` is a script-based dataset, which datasets>=3 no longer
# supports. `fla-hub/pg19` is a parquet mirror with the same schema
# {short_book_title, publication_date, url, text} and the same splits
# (28,602 train / 50 validation / 100 test).
DATASET = "fla-hub/pg19"


def book_text_iter(split, sample_frac: float | None = None, seed: int = 1337):
    rng = random.Random(seed)
    for ex in split:
        if sample_frac is not None and rng.random() > sample_frac:
            continue
        yield ex["text"]


def tokenize_split_to_bin(split, tok, eot: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    chunks: list[np.ndarray] = []
    chunk_tokens = 0
    flush_threshold = 50_000_000  # ~50M tokens (~100MB) per flush
    total = 0

    def flush() -> None:
        nonlocal chunks, chunk_tokens
        if not chunks:
            return
        arr = np.concatenate(chunks).astype(TOKEN_DTYPE)
        with open(out_path, "ab") as f:
            arr.tofile(f)
        chunks = []
        chunk_tokens = 0

    for ex in tqdm(split, desc=out_path.name):
        ids = encode(tok, ex["text"])
        ids.append(eot)
        arr = np.asarray(ids, dtype=np.int64)
        if arr.size and arr.max() >= 2 ** 16:
            raise RuntimeError("token id exceeds uint16 range")
        chunks.append(arr)
        chunk_tokens += len(arr)
        total += len(arr)
        if chunk_tokens >= flush_threshold:
            flush()
    flush()
    print(f"      wrote {total:,} tokens ({out_path.stat().st_size / 1e9:.2f} GB)")


def prepare(
    data_dir: str | Path = "data",
    vocab_size: int = 32768,
    bpe_sample_frac: float = 0.05,
    seed: int = 1337,
    force: bool = False,
) -> None:
    """Run the full pipeline: download → BPE → tokenize splits → memmap bins."""
    from datasets import load_dataset

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = data_dir / "hf_cache"
    tok_path = data_dir / "tokenizer.json"
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"

    print(f"[1/3] Loading {DATASET} (cache: {cache_dir})")
    ds = load_dataset(DATASET, cache_dir=str(cache_dir))
    print(f"      train={len(ds['train'])} books, validation={len(ds['validation'])} books")

    if tok_path.exists() and not force:
        print(f"[2/3] Loading existing tokenizer from {tok_path}")
        tok = load_tokenizer(tok_path)
    else:
        print(f"[2/3] Training byte-level BPE (vocab={vocab_size}, "
              f"sample {bpe_sample_frac:.1%} of train books)")
        tok = train_bpe(
            book_text_iter(ds["train"], sample_frac=bpe_sample_frac, seed=seed),
            save_path=tok_path,
            vocab_size=vocab_size,
        )
        print(f"      saved → {tok_path}")

    if tok.get_vocab_size() >= 2 ** 16:
        raise RuntimeError(
            f"vocab size {tok.get_vocab_size()} > uint16 max; "
            "change TOKEN_DTYPE in bookinator/data.py"
        )
    eot = eot_id(tok)

    for split_name, out_path in [("validation", val_bin), ("train", train_bin)]:
        if out_path.exists() and not force:
            print(f"[3/3] {out_path} exists; skipping (use --force to rebuild)")
            continue
        print(f"[3/3] Tokenizing {split_name} split → {out_path}")
        tokenize_split_to_bin(ds[split_name], tok, eot, out_path)

    print("Done.")
