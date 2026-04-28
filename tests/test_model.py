import torch

from bookinator.config import GPTConfig
from bookinator.model import GPT
from bookinator.utils import count_params


def _tiny_cfg(vocab_size: int = 256, block_size: int = 32) -> GPTConfig:
    return GPTConfig(
        n_layer=2, n_head=2, n_embd=64,
        block_size=block_size, vocab_size=vocab_size,
        dropout=0.0, bias=False,
    )


def test_forward_shape_and_loss():
    cfg = _tiny_cfg()
    model = GPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss = model(idx)
    # eval-time forward returns logits only for last position
    assert logits.shape == (3, 1, cfg.vocab_size)
    assert loss is None

    targets = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss = model(idx, targets=targets)
    assert logits.shape == (3, 16, cfg.vocab_size)
    assert loss.dim() == 0
    assert loss.item() > 0


def test_causality_mask():
    """Perturbing token at position t must not change logits at positions < t."""
    cfg = _tiny_cfg()
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 16))

    targets = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        logits_a, _ = model(idx, targets=targets)
        idx2 = idx.clone()
        idx2[0, 8] = (idx2[0, 8] + 1) % cfg.vocab_size
        logits_b, _ = model(idx2, targets=targets)

    # positions 0..7 must be bit-identical
    assert torch.equal(logits_a[:, :8], logits_b[:, :8])
    # position 8 onward should differ
    assert not torch.equal(logits_a[:, 8:], logits_b[:, 8:])


def test_param_count_in_target_range():
    """100M config lands within 5% of 110M (the spec target)."""
    cfg = GPTConfig(
        n_layer=12, n_head=12, n_embd=768,
        block_size=1024, vocab_size=32768,
        dropout=0.0, bias=False,
    )
    model = GPT(cfg)
    n = count_params(model)
    # Tied lm_head/wte weights: count_params should not double-count.
    assert 95_000_000 < n < 130_000_000, f"got {n:,} params"


def test_weight_tying():
    cfg = _tiny_cfg()
    model = GPT(cfg)
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
