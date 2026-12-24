"""Variant definitions from the paper (Tables I and II). Needs no ML framework."""

from __future__ import annotations

from dataclasses import asdict, dataclass

RESOLUTIONS = (96, 128, 160, 192, 224, 256, 320)
RESIZE_MARGIN = 10  # inputs are resized to resolution + 10, then cropped


@dataclass(frozen=True)
class VariantSpec:
    """One member of a variant family.

    `head_filters=None` means the unmodified MobileNetV2 head (the baseline).
    """

    name: str
    resolution: int
    width: float
    head_filters: int | None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> VariantSpec:
        return cls(**{k: d[k] for k in ("name", "resolution", "width", "head_filters")})


BASELINE = VariantSpec("mobilenetv2", 224, 1.0, None)

# V1..V7: width 0.35, last conv has 64*(3+i) filters.
SMALL = tuple(
    VariantSpec(f"v{i}", r, 0.35, 64 * (3 + i)) for i, r in enumerate(RESOLUTIONS, start=1)
)
# Vim1..Vim7 (ImageNet): width 0.5, last conv has 64*min(7+2i, 20) filters.
IMAGENET = tuple(
    VariantSpec(f"vim{i}", r, 0.5, 64 * min(7 + 2 * i, 20))
    for i, r in enumerate(RESOLUTIONS, start=1)
)

_BY_NAME = {s.name: s for s in (BASELINE, *SMALL, *IMAGENET)}


def get_variant(name: str) -> VariantSpec:
    try:
        return _BY_NAME[name.lower()]
    except KeyError:
        raise ValueError(f"unknown variant {name!r}; choose from {sorted(_BY_NAME)}") from None
