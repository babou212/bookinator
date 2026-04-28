from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class GPTConfig:
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    block_size: int = 1024
    vocab_size: int = 32768
    dropout: float = 0.0
    bias: bool = False


@dataclass
class TrainConfig:
    data_dir: str = "data"
    train_bin: str = "data/train.bin"
    val_bin: str = "data/val.bin"
    tokenizer_path: str = "data/tokenizer.json"

    batch_size: int = 8
    grad_accum_steps: int = 8

    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    warmup_steps: int = 2000
    max_steps: int = 80000

    eval_interval: int = 500
    eval_iters: int = 200
    ckpt_interval: int = 2000
    ckpt_dir: str = "checkpoints"
    ckpt_keep: int = 3

    device: str = "cuda"
    dtype: str = "bfloat16"
    compile: bool = True
    seed: int = 1337
    log_interval: int = 10


@dataclass
class Config:
    model: GPTConfig = field(default_factory=GPTConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def load_config(path: str | Path) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Config(
        model=GPTConfig(**raw.get("model", {})),
        train=TrainConfig(**raw.get("train", {})),
    )


def config_to_dict(cfg: Config) -> dict:
    return {"model": asdict(cfg.model), "train": asdict(cfg.train)}
