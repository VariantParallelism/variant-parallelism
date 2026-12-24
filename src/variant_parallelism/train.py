"""Joint training of a variant family (IoT-J paper, Section IV-B)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers, ops

from . import config as config_lib
from . import data
from .aggregate import scale_factors
from .config import VPConfig
from .models import backbone_of, build_network
from .variants import RESIZE_MARGIN, VariantSpec, get_variant


class RandomView(layers.Layer):
    """Normalise, resize to resolution + 10 and take a random crop (one offset per batch)."""

    def __init__(self, resolution: int, **kw):
        super().__init__(**kw)
        self.resolution = resolution

    def call(self, x):
        r = self.resolution
        x = tf.image.resize(tf.cast(x, tf.float32) / 127.5 - 1.0, (r + RESIZE_MARGIN,) * 2)
        o = tf.random.uniform([2], 0, RESIZE_MARGIN + 1, tf.int32)
        x = tf.slice(x, [0, o[0], o[1], 0], [tf.shape(x)[0], r, r, 3])
        return tf.cast(tf.ensure_shape(x, (None, r, r, 3)), self.compute_dtype)


class Ensemble(layers.Layer):
    """Differentiable version of compress -> decompress -> scale -> add -> softmax."""

    def __init__(self, k: int, weights, **kw):
        super().__init__(dtype="float32", **kw)
        self.k, self.factors = k, [float(w) for w in weights]

    def call(self, probs):
        total = 0.0
        for p, w in zip(probs, self.factors, strict=True):
            val, idx = ops.top_k(p, min(self.k, p.shape[-1]), sorted=False)
            sparse = ops.sum(val[..., None] * ops.one_hot(idx, p.shape[-1], dtype=p.dtype), axis=1)
            total = total + w * sparse
        return ops.softmax(total)


def reset(optimizer) -> None:
    """Clear Adam's moments and step count. With float16, the loss scale must survive this."""
    inner = getattr(optimizer, "inner_optimizer", optimizer)
    for v in inner.variables:
        if v is not inner.learning_rate:
            v.assign(ops.zeros_like(v))


def build_joint(specs: list[VariantSpec], cfg: VPConfig, weights: str | None = "imagenet"):
    info = data.DATASETS[cfg.dataset]
    inp = keras.Input((info.size, info.size, 3), name="image")
    networks = [build_network(s, info.num_classes, weights, cfg.dropout) for s in specs]
    outputs = {s.name: n(RandomView(s.resolution, name=f"view_{s.name}")(inp))
               for s, n in zip(specs, networks, strict=True)}
    if len(specs) > 1:
        outputs["ensemble"] = Ensemble(cfg.k, scale_factors(specs, cfg.alpha), name="ensemble")(
            list(outputs.values()))
    return keras.Model(inp, outputs), networks


def train(cfg: VPConfig, data_dir: str | Path, out: str | Path, limit_steps: int | None = None,
          weights: str | None = "imagenet") -> Path:
    """Train all variants of `cfg` together; saves one .keras file per variant."""
    out = Path(out)
    done = out / "history.json"
    if done.exists():
        print(f"{out} is already trained; delete it to retrain")
        return out
    (out / "variants").mkdir(parents=True, exist_ok=True)
    config_lib.save(cfg, out / "config.yaml")
    keras.utils.set_random_seed(cfg.seed)
    keras.mixed_precision.set_global_policy(cfg.precision)

    specs = [get_variant(v) for v in cfg.variants]
    joint, networks = build_joint(specs, cfg, weights)
    info = data.DATASETS[cfg.dataset]
    arrays = data.load_arrays(cfg.dataset, "train", data_dir) if info.in_memory else None
    monitor = "ensemble_accuracy" if len(specs) > 1 else "accuracy"
    names = [s.name for s in specs] + (["ensemble"] if len(specs) > 1 else [])
    # Loss weights live in variables, and the optimizer is reset by hand, so that XLA compiles
    # once per (frozen, batch size) combination and not once per phase.
    factors = {n: keras.Variable(1.0, trainable=False, dtype="float32") for n in names}

    def loss_for(name):
        def loss(y, p):
            return factors[name] * keras.losses.categorical_crossentropy(y, p)
        return loss

    history, compiled = [], None
    for i, phase in enumerate(cfg.phases):
        for n in networks:
            backbone_of(n).trainable = not phase.freeze_backbone
        for name in names:
            factors[name].assign(
                phase.ensemble_loss if name == "ensemble" else phase.variant_loss)
        if compiled != phase.freeze_backbone:
            joint.compile(optimizer=keras.optimizers.Adam(phase.lr),
                          loss={n: loss_for(n) for n in names},
                          metrics={n: ["accuracy"] for n in names}, jit_compile=cfg.jit)
            compiled = phase.freeze_backbone
        else:
            reset(joint.optimizer)
        joint.optimizer.learning_rate = phase.lr
        ds = data.train_batches(cfg.dataset, data_dir, phase.batch, cfg.mixup, cfg.rotation, arrays)
        # Every output is trained on the same labels.
        ds = ds.map(lambda x, y: (x, {n: y for n in names}))
        callbacks = [keras.callbacks.TerminateOnNaN()]
        if phase.decay_on_plateau:  # watches training accuracy, so the test set stays unseen
            callbacks.append(keras.callbacks.ReduceLROnPlateau(
                monitor, factor=0.98, patience=1, mode="max", min_delta=0.0))
        print(f"phase {i + 1}/{len(cfg.phases)}: {phase}", flush=True)
        t0 = time.time()
        h = joint.fit(ds.take(limit_steps) if limit_steps else ds, epochs=phase.epochs,
                      callbacks=callbacks, verbose=2)
        if not np.isfinite(h.history["loss"][-1]):
            raise FloatingPointError(f"loss became {h.history['loss'][-1]} in phase {i + 1}")
        if monitor not in h.history:
            raise KeyError(f"{monitor} is not among the metrics {sorted(h.history)}")
        history.append({"phase": i, "seconds": round(time.time() - t0, 1),
                        **{k: [float(x) for x in v] for k, v in h.history.items()}})
        for s, n in zip(specs, networks, strict=True):
            n.save(out / "variants" / f"{s.name}.keras")
    done.write_text(json.dumps(history))
    return out
