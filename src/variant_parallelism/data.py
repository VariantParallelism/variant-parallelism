"""Datasets. Images come out as float32 in 0..255 at a fixed square storage size."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

AUTO = tf.data.AUTOTUNE


@dataclass(frozen=True)
class DatasetInfo:
    tfds_name: str
    num_classes: int
    size: int  # storage resolution; images of other sizes are resized (aspect ratio not kept)
    test_split: str = "test"
    in_memory: bool = True
    top_m: int = 2  # second accuracy metric the paper reports


DATASETS = {
    "cifar10": DatasetInfo("cifar10", 10, 32),
    "cifar100": DatasetInfo("cifar100", 100, 32, top_m=5),
    "mnist": DatasetInfo("mnist", 10, 28),
    "fashion_mnist": DatasetInfo("fashion_mnist", 10, 28),
    "svhn": DatasetInfo("svhn_cropped", 10, 32),
    "food101": DatasetInfo("food101", 101, 256, "validation", top_m=5),
    "imagenet": DatasetInfo("imagenet2012", 1000, 256, "validation", in_memory=False, top_m=5),
}


def _prepare(info: DatasetInfo):
    def fn(x, y):
        if x.shape[-1] == 1:
            x = tf.image.grayscale_to_rgb(x)
        x = tf.cast(x, tf.float32)
        if x.shape[0] != info.size or x.shape[1] != info.size:
            x = tf.image.resize(x, (info.size, info.size))
        x = tf.ensure_shape(x, (info.size, info.size, 3))
        return tf.cast(tf.round(x), tf.uint8), tf.cast(y, tf.int32)
    return fn


def _stream(info: DatasetInfo, split: str, data_dir, shuffle_files: bool) -> tf.data.Dataset:
    name = info.test_split if split == "test" else split
    ds = tfds.load(info.tfds_name, split=name, as_supervised=True, data_dir=str(data_dir),
                   shuffle_files=shuffle_files)
    return ds.map(_prepare(info), AUTO, deterministic=not shuffle_files)


def _stream_subset(info: DatasetInfo, data_dir, focus: np.ndarray, keep: float, seed: str):
    """Training split with all images of the classes `focus` and a fixed share of the others."""
    ds = tfds.load(info.tfds_name, split="train", data_dir=str(data_dir), shuffle_files=True,
                   read_config=tfds.ReadConfig(add_tfds_id=True),
                   decoders={"image": tfds.decode.SkipDecoding()})
    chosen = tf.constant(np.isin(np.arange(info.num_classes), focus))

    def wanted(ex):  # hashing the example id gives the same subset in every epoch
        bucket = tf.strings.to_hash_bucket_fast(tf.strings.join([ex["tfds_id"], seed]), 10_000)
        return chosen[ex["label"]] | (bucket < int(keep * 10_000))

    prepare = _prepare(info)
    return ds.filter(wanted).map(
        lambda ex: prepare(tf.io.decode_jpeg(ex["image"], channels=3), ex["label"]), AUTO,
        deterministic=False)


def download(name: str, data_dir: str | Path) -> dict[str, int]:
    """Download and prepare a dataset, and decode its training images into the shared cache."""
    info = DATASETS[name]
    builder = tfds.builder(info.tfds_name, data_dir=str(data_dir))
    builder.download_and_prepare()
    if info.in_memory:
        load_arrays(name, "train", data_dir)
    return {k: v.num_examples for k, v in builder.info.splits.items()}


def load_arrays(name: str, split: str, data_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Whole split as uint8 images and int labels, in a fixed order.

    The decoded images are cached in an uncompressed file and memory-mapped, so parallel jobs
    on one machine share a single copy (Food-101 needs 15 GB).
    """
    info = DATASETS[name]
    cache = Path(data_dir) / "vp_cache"
    images, labels = (cache / f"{name}-{split}-{info.size}-{part}.npy" for part in "xy")
    if not labels.exists():  # written last
        cache.mkdir(parents=True, exist_ok=True)
        tfds_split = info.test_split if split == "test" else split
        n = tfds.builder(info.tfds_name, data_dir=str(data_dir)).info.splits[
            tfds_split].num_examples
        tmp = [f.with_suffix(f".{os.getpid()}.tmp") for f in (images, labels)]
        xs = np.lib.format.open_memmap(tmp[0], "w+", np.uint8, (n, info.size, info.size, 3))
        ys, i = np.empty(n, np.int32), 0
        for x, y in _stream(info, split, data_dir, False).batch(256).prefetch(
                4).as_numpy_iterator():
            xs[i:i + len(y)], ys[i:i + len(y)] = x, y
            i += len(y)
        if i != n:
            raise RuntimeError(f"{name}/{split}: expected {n} images, read {i}")
        xs.flush()
        with open(tmp[1], "wb") as f:
            np.save(f, ys)
        for t, f in zip(tmp, (images, labels), strict=True):
            t.replace(f)
    return np.load(images, mmap_mode="r"), np.load(labels)


def eval_batches(name: str, split: str, data_dir, batch: int) -> tf.data.Dataset:
    ds = _stream(DATASETS[name], split, data_dir, False)
    return ds.batch(batch).prefetch(AUTO)


def flip_rotate(images: tf.Tensor, max_turn: float, share: float = 0.5) -> tf.Tensor:
    """Per-image random horizontal flip; a `share` of the images is also rotated by up to
    +-max_turn full turns.

    Rotation interpolates, which blurs slightly. The 2023 code rotated every image (share=1),
    so its models never saw a sharp one and lose about one point on unrotated test images.
    """
    n, size = tf.shape(images)[0], images.shape[1]
    images = tf.image.random_flip_left_right(images)
    a = tf.random.uniform([n], -max_turn, max_turn) * 2 * math.pi
    a = tf.where(tf.random.uniform([n]) < share, a, 0.0)
    c, s, mid = tf.cos(a), tf.sin(a), (size - 1) / 2
    zero = tf.zeros([n])
    matrix = tf.stack([c, -s, mid - c * mid + s * mid, s, c, mid - s * mid - c * mid,
                       zero, zero], axis=1)
    return tf.raw_ops.ImageProjectiveTransformV3(
        images=images, transforms=matrix, output_shape=[size, size], fill_value=0.0,
        interpolation="BILINEAR", fill_mode="REFLECT")


def _mixup(images, onehot, alpha: float):
    """Pair every image with another one from the batch; a new coefficient for every pair.

    The 2023 code drew one vector of coefficients when the pipeline was built and reused it for
    the whole run. That was not intended, so it is not reproduced here.
    """
    n = tf.shape(images)[0]
    g1, g2 = tf.random.gamma([n], alpha), tf.random.gamma([n], alpha)
    lam = tf.where(g1 + g2 > 0, g1 / tf.maximum(g1 + g2, 1e-20), 1.0)
    perm = tf.random.shuffle(tf.range(n))
    lx, ly = lam[:, None, None, None], lam[:, None]
    return (images * lx + tf.gather(images, perm) * (1 - lx),
            onehot * ly + tf.gather(onehot, perm) * (1 - ly))


def index_batches(n: int, batch: int, keep: np.ndarray | None = None) -> tf.data.Dataset:
    """Index batches in a new random order every epoch, optionally from a fixed subset."""
    idx = np.arange(n) if keep is None else np.flatnonzero(keep)
    return tf.data.Dataset.from_tensor_slices(idx).shuffle(
        len(idx), reshuffle_each_iteration=True).batch(batch, drop_remainder=True)


def train_batches(name: str, data_dir, batch: int, mixup: float = 0.2, max_turn: float = 0.01,
                  arrays=None, keep: np.ndarray | None = None, augment: bool = True,
                  subset: tuple | None = None):
    """Training batches of (float images 0..255, one-hot labels).

    `keep` is a boolean mask that restricts training to a fixed subset (VIP class imbalance);
    `subset` = (classes, share, seed) does the same for datasets that do not fit in memory.
    """
    info = DATASETS[name]
    if info.in_memory:
        x, y = arrays if arrays is not None else load_arrays(name, "train", data_dir)

        def fetch(i):
            bx, by = tf.numpy_function(lambda j: (x[j], y[j]), [i], (tf.uint8, tf.int32))
            return (tf.ensure_shape(bx, (batch, info.size, info.size, 3)),
                    tf.ensure_shape(by, (batch,)))

        ds = index_batches(len(y), batch, keep).map(fetch, AUTO)
    else:
        if keep is not None:
            raise ValueError("training on a subset needs an in-memory dataset")
        ds = (_stream_subset(info, data_dir, *subset) if subset
              else _stream(info, "train", data_dir, True))
        ds = ds.shuffle(8192).batch(batch, drop_remainder=True)

    def fn(images, labels):
        images = tf.cast(images, tf.float32)
        onehot = tf.one_hot(labels, info.num_classes)
        if augment:
            images = flip_rotate(images, max_turn)
        if mixup:
            images, onehot = _mixup(images, onehot, mixup)
        return images, onehot

    return ds.map(fn, AUTO).prefetch(AUTO)
