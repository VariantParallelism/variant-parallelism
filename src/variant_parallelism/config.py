"""YAML experiment files."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class Phase:
    """One training phase. Loss weights: every variant's own loss, and the ensemble's loss."""

    epochs: int
    lr: float
    batch: int
    freeze_backbone: bool = False
    variant_loss: float = 1.0
    ensemble_loss: float = 0.0
    decay_on_plateau: bool = False


@dataclass
class VPConfig:
    dataset: str
    variants: list[str]
    phases: list[Phase]
    name: str = ""
    k: int = 2
    alpha: float = 2.0
    mixup: float = 0.2
    rotation: float = 0.01
    dropout: float = 0.1
    seed: int = 0
    jit: bool = True  # XLA: slower start (minutes for seven variants), faster steps
    # Evaluate with the random flips and rotations that were built into the 2023 models.
    legacy_view: bool = False
    precision: str = "mixed_bfloat16"  # use mixed_float16 or float32 on GPUs before Ampere

    def __post_init__(self):
        self.phases = [p if isinstance(p, Phase) else Phase(**p) for p in self.phases]
        self.name = self.name or f"vp-{self.dataset}"


@dataclass
class VIPConfig:
    dataset: str
    name: str = ""
    input_size: int = 224
    slices: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7])
    diversity_slice: int = 3
    strategies: list[str] = field(default_factory=lambda: ["filter", "crop", "imbalance"])
    kd_ablation: bool = False  # also train the slices and the imbalance set without KD
    kd_alpha: float = 0.1
    kd_temperature: float = 10.0
    imbalance_keep: float = 0.7
    teacher_frozen_epochs: int = 2
    teacher_finetune_epochs: int = 10
    teacher_lr: float = 1e-4
    frozen_epochs: int = 10
    frozen_lr: float = 1e-2
    finetune_epochs: int = 10
    finetune_lr: float = 1e-3
    student_flip: bool = False  # random horizontal flips for every student
    batch: int = 128
    seed: int = 0
    precision: str = "mixed_bfloat16"  # use mixed_float16 or float32 on GPUs before Ampere

    def __post_init__(self):
        self.name = self.name or f"vip-{self.dataset}"


def load(path: str | Path, overrides: list[str] = ()) -> VPConfig | VIPConfig:
    """Read a config. `overrides` are KEY=VALUE strings for top-level keys."""
    raw = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        raw[key] = yaml.safe_load(value)
    paper = raw.pop("paper")
    if paper not in ("vp", "vip"):
        raise ValueError(f"`paper` must be vp or vip, got {paper!r}")
    return (VPConfig if paper == "vp" else VIPConfig)(**raw)


def save(cfg: VPConfig | VIPConfig, path: str | Path) -> None:
    paper = "vp" if isinstance(cfg, VPConfig) else "vip"
    Path(path).write_text(yaml.safe_dump({"paper": paper, **asdict(cfg)}, sort_keys=False))
