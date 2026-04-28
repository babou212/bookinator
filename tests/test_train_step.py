"""Sanity: a few SGD steps on a fixed batch with a tiny model lower the loss."""
import torch

from bookinator.config import GPTConfig
from bookinator.model import GPT
from bookinator.utils import configure_optimizers, set_seed


def test_loss_decreases_on_fixed_batch():
    set_seed(0)
    cfg = GPTConfig(
        n_layer=2, n_head=2, n_embd=64,
        block_size=32, vocab_size=256,
        dropout=0.0, bias=False,
    )
    model = GPT(cfg)
    optimizer = configure_optimizers(
        model, weight_decay=0.0, learning_rate=3e-3,
        betas=(0.9, 0.95), device_type="cpu",
    )

    torch.manual_seed(42)
    x = torch.randint(0, cfg.vocab_size, (4, 16))
    y = torch.randint(0, cfg.vocab_size, (4, 16))

    model.train()
    losses = []
    for _ in range(30):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < 0.5 * losses[0], (
        f"loss did not halve: start={losses[0]:.3f} end={losses[-1]:.3f}"
    )
