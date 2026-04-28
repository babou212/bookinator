"""Training loop: bf16 autocast, grad accumulation, cosine+warmup LR, ckpt save/resume."""
from __future__ import annotations

import json
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bookinator.config import Config, GPTConfig, TrainConfig, load_config
from bookinator.data import open_memmap, get_batch
from bookinator.model import GPT
from bookinator.utils import configure_optimizers, count_params, get_lr, set_seed

DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def _autocast_ctx(device: str, dtype: torch.dtype):
    if device.startswith("cuda") and dtype != torch.float32:
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


@torch.no_grad()
def estimate_val_loss(
    model: torch.nn.Module,
    val_data: np.memmap,
    batch_size: int,
    block_size: int,
    eval_iters: int,
    device: str,
    dtype: torch.dtype,
) -> float:
    model.eval()
    losses = torch.zeros(eval_iters, device="cpu")
    rng = np.random.default_rng()
    for i in range(eval_iters):
        x, y = get_batch(val_data, batch_size, block_size, device, generator=rng)
        with _autocast_ctx(device, dtype):
            _, loss = model(x, targets=y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: Config,
    best_val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": _unwrap(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "config": {"model": asdict(cfg.model), "train": asdict(cfg.train)},
        "best_val_loss": best_val_loss,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def rotate_checkpoints(ckpt_dir: Path, keep: int) -> None:
    """Keep the `keep` most recent ckpt_<step>.pt files (latest + best preserved)."""
    snaps = sorted(
        ckpt_dir.glob("ckpt_step*.pt"),
        key=lambda p: int(p.stem.split("step")[-1]),
    )
    for old in snaps[:-keep]:
        old.unlink(missing_ok=True)


def load_checkpoint(path: str | Path, device: str) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def run_train(
    cfg: Config,
    resume: str | Path | None = None,
    use_wandb: bool = False,
) -> None:
    tcfg: TrainConfig = cfg.train
    mcfg: GPTConfig = cfg.model

    set_seed(tcfg.seed)
    device = tcfg.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        device = "cpu"
    dtype = DTYPES[tcfg.dtype]
    if device == "cpu":
        dtype = torch.float32

    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")

    print(f"[device] {device}  [dtype] {dtype}")

    train_data = open_memmap(tcfg.train_bin)
    val_data = open_memmap(tcfg.val_bin)
    print(f"[data] train tokens: {len(train_data):,}  val tokens: {len(val_data):,}")

    model = GPT(mcfg).to(device)
    print(f"[model] {count_params(model):,} params")

    optimizer = configure_optimizers(
        model,
        weight_decay=tcfg.weight_decay,
        learning_rate=tcfg.learning_rate,
        betas=(tcfg.beta1, tcfg.beta2),
        device_type="cuda" if device.startswith("cuda") else "cpu",
    )

    start_step = 0
    best_val_loss = float("inf")
    if resume:
        ck = load_checkpoint(resume, device=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_step = ck["step"] + 1
        best_val_loss = ck.get("best_val_loss", float("inf"))
        print(f"[resume] from {resume} at step {start_step} (best_val={best_val_loss:.4f})")

    if tcfg.compile and device.startswith("cuda"):
        try:
            model = torch.compile(model)
            print("[compile] torch.compile enabled")
        except Exception as e:
            print(f"[compile] disabled (error: {e})")

    run = None
    if use_wandb:
        import wandb

        run = wandb.init(project="bookinator", config={"model": asdict(mcfg), "train": asdict(tcfg)})

    ckpt_dir = Path(tcfg.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(tcfg.seed)
    model.train()
    t0 = time.time()
    tokens_seen = 0

    for step in range(start_step, tcfg.max_steps):
        lr = get_lr(step, tcfg.warmup_steps, tcfg.max_steps, tcfg.learning_rate, tcfg.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for micro in range(tcfg.grad_accum_steps):
            x, y = get_batch(train_data, tcfg.batch_size, mcfg.block_size, device, generator=rng)
            with _autocast_ctx(device, dtype):
                _, loss = model(x, targets=y)
                loss = loss / tcfg.grad_accum_steps
            loss.backward()
            loss_accum += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

        tokens_seen += tcfg.batch_size * tcfg.grad_accum_steps * mcfg.block_size

        if step % tcfg.log_interval == 0 or step == tcfg.max_steps - 1:
            dt = time.time() - t0
            tps = tokens_seen / dt if dt > 0 else 0.0
            print(
                f"step {step:6d}  loss {loss_accum:.4f}  lr {lr:.2e}  "
                f"grad_norm {grad_norm:.2f}  tok/s {tps:,.0f}"
            )
            if run is not None:
                run.log({
                    "train/loss": loss_accum,
                    "train/lr": lr,
                    "train/grad_norm": float(grad_norm),
                    "train/tokens_per_sec": tps,
                    "train/tokens_seen": tokens_seen,
                    "step": step,
                })

        if tcfg.eval_interval > 0 and step % tcfg.eval_interval == 0 and step > start_step:
            val_loss = estimate_val_loss(
                model, val_data, tcfg.batch_size, mcfg.block_size,
                tcfg.eval_iters, device, dtype,
            )
            print(f"[eval] step {step}  val_loss {val_loss:.4f}")
            if run is not None:
                run.log({"val/loss": val_loss, "step": step})
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(ckpt_dir / "ckpt_best.pt", model, optimizer, step, cfg, best_val_loss)

        if tcfg.ckpt_interval > 0 and step > start_step and step % tcfg.ckpt_interval == 0:
            save_checkpoint(ckpt_dir / f"ckpt_step{step}.pt", model, optimizer, step, cfg, best_val_loss)
            save_checkpoint(ckpt_dir / "ckpt_latest.pt", model, optimizer, step, cfg, best_val_loss)
            rotate_checkpoints(ckpt_dir, tcfg.ckpt_keep)

    save_checkpoint(ckpt_dir / "ckpt_latest.pt", model, optimizer, tcfg.max_steps - 1, cfg, best_val_loss)
    if run is not None:
        run.finish()
    print(f"[done] best_val_loss={best_val_loss:.4f}")


def main_from_path(config_path: str, resume: str | None = None, use_wandb: bool = False) -> None:
    cfg = load_config(config_path)
    print(f"[config] {config_path}")
    print(json.dumps({"model": asdict(cfg.model), "train": asdict(cfg.train)}, indent=2))
    run_train(cfg, resume=resume, use_wandb=use_wandb)
