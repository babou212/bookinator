"""Typer CLI. `bookinator tokenize | train | generate`."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, help="Bookinator: from-scratch GPT trained on PG-19.")


@app.command()
def tokenize(
    data_dir: str = typer.Option("data", help="Output directory for cache/tokenizer/bins."),
    vocab_size: int = typer.Option(32768, help="BPE vocab size (must be < 65536 for uint16)."),
    bpe_sample_frac: float = typer.Option(0.05, help="Fraction of train books used for BPE training."),
    seed: int = typer.Option(1337),
    force: bool = typer.Option(False, "--force", help="Rebuild artifacts even if they exist."),
) -> None:
    """Download PG-19, train BPE, write {train,val}.bin memmap streams."""
    from bookinator.prepare import prepare

    prepare(
        data_dir=data_dir,
        vocab_size=vocab_size,
        bpe_sample_frac=bpe_sample_frac,
        seed=seed,
        force=force,
    )


@app.command()
def train(
    config: str = typer.Option(..., "--config", "-c", help="Path to YAML config."),
    resume: Optional[str] = typer.Option(None, "--resume", help="Path to checkpoint to resume from."),
    wandb: bool = typer.Option(False, "--wandb", help="Enable wandb logging."),
) -> None:
    """Train the model."""
    from bookinator.train import main_from_path

    main_from_path(config, resume=resume, use_wandb=wandb)


@app.command()
def generate(
    prompt: str = typer.Argument(..., help="Prompt text."),
    checkpoint: str = typer.Option("checkpoints/ckpt_latest.pt", "--checkpoint", "-c"),
    max_new_tokens: int = typer.Option(512, "--max-new-tokens", "-n"),
    temperature: float = typer.Option(0.8, "--temperature", "-t"),
    top_k: Optional[int] = typer.Option(50, "--top-k"),
    top_p: Optional[float] = typer.Option(0.95, "--top-p"),
    seed: Optional[int] = typer.Option(None, "--seed"),
    device: Optional[str] = typer.Option(None, "--device", help="cuda | cpu (auto if omitted)."),
) -> None:
    """Generate text from a prompt."""
    from bookinator.generate import generate as _g

    out = _g(
        prompt,
        checkpoint=checkpoint,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
        device=device,
    )
    typer.echo(out)


if __name__ == "__main__":
    app()
