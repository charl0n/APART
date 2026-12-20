"""Experiment configuration: one small YAML file per dataset in ``configs/``."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int
    num_layers: int
    embedding_dim: int
    dropout: float


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int
    pretrain_epochs: int
    joint_epochs: int
    pretrain_lr: float
    joint_lr: float
    weight_decay: float


@dataclass(frozen=True)
class Config:
    seed: int
    model: ModelConfig
    training: TrainingConfig


def _build(cls: type, values: Any, where: str):
    if not isinstance(values, dict):
        raise ValueError(f"{where}: expected a mapping")
    hints = get_type_hints(cls)
    names = {field.name for field in fields(cls)}
    unknown, missing = set(values) - names, names - set(values)
    if unknown or missing:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
    built = {}
    for name, value in values.items():
        kind = hints[name]
        if kind in (int, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or kind(value) != value:
                raise ValueError(f"{where}.{name}: expected {kind.__name__}, got {value!r}")
            built[name] = kind(value)
        else:
            built[name] = _build(kind, value, f"{where}.{name}")
    return cls(**built)


def load_config(path: Path) -> Config:
    config = _build(Config, yaml.safe_load(path.read_text(encoding="utf-8")), path.name)
    if config.model.num_layers < 1:
        raise ValueError(f"{path.name}: model.num_layers must be at least 1")
    return config
