"""Cache every variant's test predictions, so that all analyses run offline in seconds."""

from __future__ import annotations

from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from . import data
from .models import deployable
from .variants import get_variant


def predict_split(models: dict[str, keras.Model], dataset: str, data_dir, batch: int = 256,
                  split: str = "test", legacy_view: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Returns probabilities (V, N, C) as float32 and labels (N,)."""
    fns = [tf.function(lambda x, m=m: m(x, training=False), jit_compile=True,
                       reduce_retracing=True) for m in models.values()]
    probs, labels = [[] for _ in fns], []
    for x, y in data.eval_batches(dataset, split, data_dir, batch):
        n = len(y)
        if n < batch:  # pad the last batch, so that XLA compiles only one shape
            x = tf.concat([x, tf.zeros([batch - n, *x.shape[1:]], x.dtype)], 0)
        x = tf.cast(x, tf.float32)
        if legacy_view:
            with tf.device("/CPU:0"):
                x = data.flip_rotate(x, 0.01, share=1.0)
        for p, f in zip(probs, fns, strict=True):
            p.append(f(x).numpy()[:n])
        labels.append(y.numpy())
    return np.stack([np.concatenate(p) for p in probs]), np.concatenate(labels)


def predict_run(run: str | Path, dataset: str, names: list[str], data_dir,
                legacy_view: bool = False) -> Path:
    run = Path(run)
    size = data.DATASETS[dataset].size
    models = {}
    for name in names:
        net = keras.models.load_model(run / "variants" / f"{name}.keras", compile=False)
        models[name] = deployable(net, get_variant(name), size)
    probs, labels = predict_split(models, dataset, data_dir, legacy_view=legacy_view)
    np.savez(run / "predictions.npz", names=np.array(names), probs=probs, labels=labels)
    return run / "predictions.npz"
