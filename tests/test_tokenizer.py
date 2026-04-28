import numpy as np
import torch

from bookinator.data import TOKEN_DTYPE, get_batch, write_tokens
from bookinator.tokenizer import EOT, decode, encode, eot_id, load_tokenizer, train_bpe

LITERARY = [
    "It was the best of times, it was the worst of times.",
    "Call me Ishmael.",
    "All happy families are alike; each unhappy family is unhappy in its own way.",
    "The lighthouse keeper closed the heavy door against the wind.",
    "Stately, plump Buck Mulligan came from the stairhead.",
    "He was an old man who fished alone in a skiff in the Gulf Stream.",
    "I am an invisible man.",
    "Mother died today. Or maybe yesterday, I can't be sure.",
    "Many years later, as he faced the firing squad, Colonel Aureliano Buendía was to remember.",
    "Whether I shall turn out to be the hero of my own life, these pages must show.",
]


def _train_small(tmp_path):
    save = tmp_path / "tok.json"
    tok = train_bpe(iter(LITERARY * 50), save_path=save, vocab_size=512)
    return tok, save


def test_roundtrip(tmp_path):
    tok, _ = _train_small(tmp_path)
    for s in LITERARY:
        ids = encode(tok, s)
        out = decode(tok, ids)
        assert out == s, f"roundtrip failed: {s!r} → {out!r}"


def test_load_from_disk(tmp_path):
    tok, save = _train_small(tmp_path)
    tok2 = load_tokenizer(save)
    for s in LITERARY:
        assert encode(tok, s) == encode(tok2, s)


def test_eot_present(tmp_path):
    tok, _ = _train_small(tmp_path)
    eid = eot_id(tok)
    assert isinstance(eid, int)
    assert tok.id_to_token(eid) == EOT


def test_get_batch_shapes(tmp_path):
    bin_path = tmp_path / "tokens.bin"
    rng = np.random.default_rng(0)
    fake = rng.integers(0, 32768, size=10_000, dtype=np.int64)
    write_tokens(bin_path, fake)

    data = np.memmap(bin_path, dtype=TOKEN_DTYPE, mode="r")
    x, y = get_batch(data, batch_size=4, block_size=64, device="cpu",
                     generator=np.random.default_rng(0))
    assert x.shape == (4, 64) and y.shape == (4, 64)
    assert x.dtype == torch.long
    # y[i, t] should equal x[i, t+1] within the same window
    x2, y2 = get_batch(data, batch_size=4, block_size=64, device="cpu",
                       generator=np.random.default_rng(0))
    assert torch.equal(x, x2) and torch.equal(y, y2)
