"""Compression, decompression, scaling and aggregation of predictions. NumPy only.

Everything here is shared by the offline evaluation and the distributed runtime, so the
numbers in the reports are produced by the same code that runs on the requester node.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .variants import VariantSpec


def compress(probs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k values and class indices along the last axis, highest first."""
    k = min(k, probs.shape[-1])
    idx = np.argpartition(-probs, k - 1, axis=-1)[..., :k]
    val = np.take_along_axis(probs, idx, axis=-1)
    order = np.argsort(-val, axis=-1, kind="stable")
    return np.take_along_axis(val, order, axis=-1), np.take_along_axis(idx, order, axis=-1)


def decompress(values: np.ndarray, indices: np.ndarray, num_classes: int) -> np.ndarray:
    """Scatter top-k values back into full-length vectors; classes not sent become 0."""
    out = np.zeros((*values.shape[:-1], num_classes), dtype=np.float32)
    np.put_along_axis(out, indices.astype(np.int64), values.astype(np.float32), axis=-1)
    return out


def scale_factors(specs: Sequence[VariantSpec], alpha: float = 2.0) -> np.ndarray:
    """Eq. (1): (rho_i / max(rho)) * (d_i / min(d)) ** alpha.

    max and min are taken over the whole deployed family, not over whoever answered, so a
    variant's weight does not change when another node fails.
    """
    rho = np.array([s.resolution for s in specs], dtype=np.float64)
    d = np.array([s.width for s in specs], dtype=np.float64)
    return (rho / rho.max() * (d / d.min()) ** alpha).astype(np.float32)


def aggregate(vectors: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted sum over variants. `vectors` is (V, ..., C).

    The paper applies a softmax afterwards. It is monotonic, so it never changes the
    ranking; we normalise to sum 1 instead, which gives more readable confidences.
    """
    if weights is not None:
        vectors = vectors * np.asarray(weights, np.float32).reshape(-1, *[1] * (vectors.ndim - 1))
    total = vectors.sum(axis=0)
    return total / np.maximum(total.sum(axis=-1, keepdims=True), 1e-12)


def payload_bytes(k: int, num_classes: int, fp_bytes: int = 4) -> int:
    """Eq. (3): message size in bytes. Index is 1 byte for up to 256 classes, else 2."""
    index_bytes = 1 if num_classes <= 256 else 2
    if k == 1:
        return index_bytes
    return min(k * (fp_bytes + index_bytes), fp_bytes * num_classes)


def topm_accuracy(
    scores: np.ndarray, labels: np.ndarray, m: int = 1, ties: str = "strict"
) -> float:
    """Top-m accuracy in percent.

    ties="strict": a zero score is never a hit, and other ties are broken by class index.
    ties="keras":  what `tf.math.in_top_k` does: every class tied with the m-th score is a
                   hit. After top-k compression most scores are exactly 0, so this can count
                   classes that no variant predicted. The 2024 paper's top-m numbers for
                   small k are inflated by this; see docs/reproduction.md.
    """
    true = np.take_along_axis(scores, labels[:, None].astype(np.int64), axis=1)
    higher = (scores > true).sum(axis=1)
    if ties == "keras":
        return float(100 * np.mean(higher < m))
    if ties != "strict":
        raise ValueError(f"unknown tie rule {ties!r}")
    before = (scores == true) & (np.arange(scores.shape[1])[None] < labels[:, None])
    return float(100 * np.mean((higher + before.sum(axis=1) < m) & (true[:, 0] > 0)))
