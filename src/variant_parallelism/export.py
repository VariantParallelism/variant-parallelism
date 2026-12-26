"""Export trained variants to TFLite, with a manifest the requester node can read."""

from __future__ import annotations

import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from . import config as config_lib
from . import data, models, vip
from .aggregate import scale_factors
from .runtime.worker import TFLiteModel
from .variants import get_variant

QUANT = ("float32", "dynamic", "int8")


def to_tflite(model: keras.Model, input_size: int, quant: str = "dynamic",
              calibration: np.ndarray | None = None) -> bytes:
    """uint8 image in, float32 probabilities out, whatever the internal precision."""
    if quant not in QUANT:
        raise ValueError(f"quant must be one of {QUANT}")
    fn = tf.function(lambda image: model(tf.cast(image, tf.float32), training=False),
                     input_signature=[tf.TensorSpec((1, input_size, input_size, 3), tf.uint8)])
    # The converter does not inline Keras 3 variables by itself: without this step the file
    # contains uninitialised weights and predicts NaN.
    frozen = convert_variables_to_constants_v2(fn.get_concrete_function())
    conv = tf.lite.TFLiteConverter.from_concrete_functions([frozen], model)
    if quant != "float32":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if quant == "int8":
        if calibration is None:
            raise ValueError("int8 needs calibration images")
        conv.representative_dataset = lambda: ([x[None]] for x in calibration)
    return conv.convert()


def check(blob: bytes, model: keras.Model, images: np.ndarray, name: str) -> float:
    """Compare the TFLite file with the Keras model; returns the share of equal labels."""
    lite = TFLiteModel(blob)
    got = np.stack([lite(x) for x in images])
    want = keras.ops.convert_to_numpy(model(images.astype("float32"), training=False))
    agree = float(np.mean(got.argmax(-1) == want.argmax(-1)))
    if not np.isfinite(got).all() or agree < 0.8:
        raise RuntimeError(f"{name}: exported model disagrees with Keras (agreement {agree:.0%})")
    return agree


def _float32(net: keras.Model) -> keras.Model:
    """Rebuild a mixed-precision network in float32, so that no float16 casts are exported."""
    cfg = json.loads(net.to_json())

    def strip(node):
        if isinstance(node, dict):
            if node.get("class_name") == "DTypePolicy":
                node["config"]["name"] = "float32"
            for v in node.values():
                strip(v)
        elif isinstance(node, list):
            for v in node:
                strip(v)
        return node

    new = keras.models.model_from_json(json.dumps(strip(cfg)))
    new.set_weights(net.get_weights())
    return new


def export_run(run: str | Path, data_dir, quant: str = "dynamic", names: list[str] | None = None,
               out: str | Path | None = None) -> Path:
    run = Path(run)
    cfg = config_lib.load(run / "config.yaml")
    info = data.DATASETS[cfg.dataset]
    out = Path(out) if out else run / f"tflite-{quant}"
    out.mkdir(parents=True, exist_ok=True)
    keras.mixed_precision.set_global_policy("float32")
    # Calibration must not see test images; the comparison with Keras may.
    split = "train" if quant == "int8" else "test"
    samples = next(iter(data.eval_batches(cfg.dataset, split, data_dir, 200)))[0].numpy()

    is_vp = isinstance(cfg, config_lib.VPConfig)
    if is_vp:
        names = names or cfg.variants
        weights = scale_factors([get_variant(n) for n in names], cfg.alpha)
    else:
        students = {s.name: s for s in vip.plan(cfg)}
        names = names or [n for n, s in students.items() if s.strategy == "imbalance" and s.kd]
        weights = np.ones(len(names))
    entries = []
    for name, weight in zip(names, weights, strict=True):
        net = _float32(keras.models.load_model(run / "variants" / f"{name}.keras", compile=False))
        full = (models.deployable(net, get_variant(name), info.size) if is_vp
                else vip.deployable(net, info.size))
        blob = to_tflite(full, info.size, quant, samples)
        agree = check(blob, full, samples[:64], name)
        (out / f"{name}.tflite").write_bytes(blob)
        entries.append({"name": name, "file": f"{name}.tflite", "bytes": len(blob),
                        "params": net.count_params(), "macs": models.count_macs(net),
                        "weight": round(float(weight), 6)})
        print(f"{name}: {len(blob) / 1e6:.2f} MB, same label as Keras on {agree:.0%} of 64 images",
              flush=True)
    (out / "manifest.json").write_text(json.dumps(
        {"dataset": cfg.dataset, "input_size": info.size, "num_classes": info.num_classes,
         "quant": quant, "variants": entries}, indent=2))
    return out
