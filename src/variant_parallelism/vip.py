"""VIP (GLOBECOM Workshops 2025): ResNet50 slices, knowledge distillation and diversity strategies.

The original code of that paper was not available, so this follows the text of the paper.
Everything the paper leaves open is listed in docs/reproduction.md.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers, ops

from . import config as config_lib
from . import data
from .config import VIPConfig

# Slice points after a ReLU. The paper gives only sizes (Table I); these layers match them.
SLICES = {
    1: "conv2_block2_1_relu",
    2: "conv3_block2_1_relu",
    3: "conv4_block2_1_relu",
    4: "conv4_block4_1_relu",
    5: "conv5_block1_1_relu",
    6: "conv5_block2_1_relu",
    7: "conv5_block3_1_relu",
}
FILTERS = ("flip_left_right", "rotate_90", "random_saturation", "random_contrast", "random_hue")
CROPS = tuple((place, cut) for place in ("center", "corner") for cut in (0.06, 0.12, 0.15, 0.20))
GROUPS = 10


@dataclass(frozen=True)
class Student:
    name: str
    slice: int
    strategy: str = "plain"  # plain, filter, crop or imbalance
    member: int = 0
    kd: bool = True


def plan(cfg: VIPConfig) -> list[Student]:
    """Every student needed for Figures 1 to 5."""
    out = [Student(f"s{i}", i) for i in cfg.slices]
    base = cfg.diversity_slice
    count = {"filter": len(FILTERS), "crop": len(CROPS), "imbalance": GROUPS}
    for strategy in cfg.strategies:
        out += [Student(f"s{base}-{strategy}{m + 1}", base, strategy, m)
                for m in range(count[strategy])]
    if cfg.kd_ablation:
        out += [Student(f"{s.name}-nokd", s.slice, s.strategy, s.member, False)
                for s in list(out) if s.strategy in ("plain", "imbalance")]
    return out


def view(images, strategy: str, member: int, training: bool = True):
    """Input transform of one ensemble member, on float images in 0..255."""
    if strategy == "filter":
        name = FILTERS[member]
        if name == "flip_left_right":
            return tf.reverse(images, [2])
        if name == "rotate_90":
            return tf.reverse(tf.transpose(images, [0, 2, 1, 3]), [1])
        if not training:  # random photometric changes have no fixed counterpart at inference
            return images
        x = images / 255.0
        if name == "random_saturation":
            x = tf.image.random_saturation(x, 0.5, 1.5)
        elif name == "random_contrast":
            x = tf.image.random_contrast(x, 0.5, 1.5)
        else:
            x = tf.image.random_hue(x, 0.2)
        return tf.clip_by_value(x, 0.0, 1.0) * 255.0
    if strategy == "crop":
        place, cut = CROPS[member]
        size = images.shape[1]
        side = max(1, round(size * (1 - cut)))
        off = (size - side) // 2 if place == "center" else 0
        return images[:, off:off + side, off:off + side]
    return images


def imbalance_mask(labels: np.ndarray, num_classes: int, member: int, keep: float,
                   seed: int) -> np.ndarray:
    """All samples of one tenth of the classes, and a fixed fraction `keep` of the others."""
    focus = np.array_split(np.arange(num_classes), GROUPS)[member]
    rng = np.random.default_rng([seed, member])
    return np.isin(labels, focus) | (rng.random(len(labels)) < keep)


class Preprocess(layers.Layer):
    """Resize raw 0..255 images and apply ResNet50's (Caffe style) normalisation."""

    def __init__(self, size: int, **kw):
        super().__init__(**kw)
        self.size = size

    def call(self, x):
        x = tf.image.resize(tf.cast(x, tf.float32), (self.size, self.size))
        x = tf.reverse(x, [-1]) - tf.constant([103.939, 116.779, 123.68])
        return tf.cast(x, self.compute_dtype)


def _with_head(backbone: keras.Model, size: int, num_classes: int, name: str) -> keras.Model:
    inp = keras.Input((size, size, 3), name="pixels")
    x = layers.GlobalAveragePooling2D(name="pool")(backbone(inp))
    x = layers.Dense(num_classes, name="logits", dtype="float32")(x)
    return keras.Model(inp, layers.Softmax(name="probs", dtype="float32")(x), name=name)


def build_teacher(size: int, num_classes: int, weights: str | None = "imagenet") -> keras.Model:
    base = keras.applications.ResNet50(include_top=False, weights=weights,
                                       input_shape=(size, size, 3))
    net = _with_head(base, size, num_classes, "teacher")
    if weights == "imagenet" and num_classes == 1000:  # the published classifier fits as it is
        full = keras.applications.ResNet50(weights=weights)
        net.get_layer("logits").set_weights(full.get_layer("predictions").get_weights())
    return net


def _backbone(net: keras.Model) -> keras.Model:
    return next(layer for layer in net.layers if isinstance(layer, keras.Model))


def build_student(teacher: keras.Model, index: int, name: str) -> keras.Model:
    """Copy the teacher up to a slice point, including its trained weights, and add a head."""
    full = _backbone(teacher)
    cut = keras.Model(full.input, full.get_layer(SLICES[index]).output)
    backbone = keras.models.clone_model(cut)
    backbone.set_weights(cut.get_weights())
    return _with_head(backbone, teacher.input_shape[1], teacher.output_shape[-1], name)


class Trainer(keras.Model):
    """Cross-entropy, or alpha * cross-entropy + (1 - alpha) * T^2 * KL(teacher || student)."""

    def __init__(self, net, teacher=None, alpha=0.1, temperature=10.0):
        super().__init__()
        self.net, self.alpha, self.temperature = net, alpha, temperature
        self.logits = keras.Model(net.input, net.get_layer("logits").output)
        self.prep = Preprocess(net.input_shape[1])
        self.teacher = None
        if teacher is not None:
            self.teacher = keras.Model(teacher.input, teacher.get_layer("logits").output)
            self.teacher.trainable = False

    def call(self, x, training=False):
        x = self.prep(x)
        student = self.logits(x, training=training)
        if self.teacher is not None and training:
            soft = ops.stop_gradient(self.teacher(x, training=False))
            return ops.concatenate([student, soft], axis=-1)
        return student

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, training=True):
        c = y.shape[-1]
        student = y_pred[:, :c]
        hard = ops.mean(keras.losses.categorical_crossentropy(y, student, from_logits=True))
        if self.teacher is None:
            return hard
        t = self.temperature
        p = ops.softmax(y_pred[:, c:] / t)
        kl = ops.sum(p * (ops.log_softmax(y_pred[:, c:] / t) - ops.log_softmax(student / t)), -1)
        return self.alpha * hard + (1 - self.alpha) * t * t * ops.mean(kl)


def _accuracy(y, y_pred):
    return ops.cast(ops.argmax(y, -1) == ops.argmax(y_pred[:, :y.shape[-1]], -1), "float32")


def _fit(net, teacher, make_data, schedule, cfg: VIPConfig, limit_steps=None) -> list[dict]:
    log = []
    trainer = Trainer(net, teacher, cfg.kd_alpha, cfg.kd_temperature)
    for frozen, epochs, lr in schedule:
        if not epochs:
            continue
        _backbone(net).trainable = not frozen
        trainer.compile(optimizer=keras.optimizers.Adam(lr), metrics=[_accuracy], jit_compile=True)
        ds = make_data()
        t0 = time.time()
        h = trainer.fit(ds.take(limit_steps) if limit_steps else ds, epochs=epochs, verbose=0,
                        callbacks=[keras.callbacks.TerminateOnNaN()])
        if not np.isfinite(h.history["loss"][-1]):
            raise FloatingPointError(f"{net.name}: loss became {h.history['loss'][-1]}")
        log.append({"frozen": frozen, "seconds": round(time.time() - t0, 1),
                    **{k: [float(v) for v in vs] for k, vs in h.history.items()}})
    return log


def train(cfg: VIPConfig, data_dir, out: str | Path, limit_steps: int | None = None,
          weights: str | None = "imagenet", shard: tuple[int, int] = (0, 1),
          teacher_only: bool = False) -> Path:
    """Train the teacher, then all students. Finished models are skipped, so runs can resume.

    `shard=(i, n)` trains every n-th student only, to split the work over several GPUs.
    """
    out = Path(out)
    (out / "variants").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    config_lib.save(cfg, out / "config.yaml")
    keras.mixed_precision.set_global_policy(cfg.precision)
    info = data.DATASETS[cfg.dataset]
    arrays = data.load_arrays(cfg.dataset, "train", data_dir) if info.in_memory else None

    def finish(net, name, log):
        tmp = out / "variants" / f"{name}.tmp.keras"
        net.save(tmp)
        tmp.rename(out / "variants" / f"{name}.keras")
        (out / "logs" / f"{name}.json").write_text(json.dumps(log))
        if not log:
            print(f"{name}: pretrained, not trained further", flush=True)
            return
        last = next(v[-1] for k, v in reversed(log[-1].items()) if "accuracy" in k)
        print(f"{name}: train accuracy {100 * last:.2f}%, "
              f"{sum(p['seconds'] for p in log):.0f} s", flush=True)

    def batches(strategy="plain", member=0):
        keep = subset = None
        if strategy == "imbalance" and arrays is None:
            focus = np.array_split(np.arange(info.num_classes), GROUPS)[member]
            subset = (focus, cfg.imbalance_keep, f"-{cfg.seed}-{member}")
        elif strategy == "imbalance":
            keep = imbalance_mask(arrays[1], info.num_classes, member, cfg.imbalance_keep,
                                  cfg.seed)
        ds = data.train_batches(cfg.dataset, data_dir, cfg.batch, 0.0, 0.0, arrays, keep,
                                augment=cfg.student_flip, subset=subset)
        if strategy in ("filter", "crop"):
            ds = ds.map(lambda x, y: (view(x, strategy, member), y), data.AUTO)
        return ds.prefetch(data.AUTO)

    teacher_path = out / "variants" / "teacher.keras"
    if teacher_path.exists():
        teacher = keras.models.load_model(teacher_path, compile=False)
    elif shard[1] > 1:
        raise FileNotFoundError("train the teacher first, with --teacher-only")
    else:
        keras.utils.set_random_seed(cfg.seed)
        teacher = build_teacher(cfg.input_size, info.num_classes, weights)

        def teacher_data():  # flips only: the teacher should be good, not diverse
            return data.train_batches(cfg.dataset, data_dir, cfg.batch, 0.0, 0.0, arrays)
        log = _fit(teacher, None, teacher_data,
                   [(True, cfg.teacher_frozen_epochs, 1e-3),
                    (False, cfg.teacher_finetune_epochs, cfg.teacher_lr)], cfg, limit_steps)
        finish(teacher, "teacher", log)

    if teacher_only:
        return out
    schedule = [(True, cfg.frozen_epochs, cfg.frozen_lr),
                (False, cfg.finetune_epochs, cfg.finetune_lr)]
    for i, s in enumerate(plan(cfg)):
        if i % shard[1] != shard[0] or (out / "variants" / f"{s.name}.keras").exists():
            continue
        keras.utils.set_random_seed(
            cfg.seed + int(hashlib.sha256(s.name.encode()).hexdigest()[:6], 16))
        net = build_student(teacher, s.slice, s.name)
        log = _fit(net, teacher if s.kd else None,
                   lambda s=s: batches(s.strategy, s.member), schedule, cfg, limit_steps)
        finish(net, s.name, log)
    return out


class View(layers.Layer):
    def __init__(self, strategy, member, **kw):
        super().__init__(**kw)
        self.strategy, self.member = strategy, member

    def call(self, x):
        return view(tf.cast(x, tf.float32), self.strategy, self.member, training=False)


def deployable(net: keras.Model, input_size: int, student: Student | None = None) -> keras.Model:
    """Raw 0..255 image -> probabilities. With `student`, its view is also applied at inference."""
    inp = keras.Input((input_size, input_size, 3), name="image")
    x = inp
    if student is not None and student.strategy in ("filter", "crop"):
        x = View(student.strategy, student.member, dtype="float32")(x)
    x = Preprocess(net.input_shape[1], dtype="float32")(x)
    return keras.Model(inp, net(x, training=False), name=f"{net.name}_deploy")


def predict(run: str | Path, cfg: VIPConfig, data_dir) -> Path:
    """Cache test predictions of the teacher and all students, with and without their view."""
    from .predict import predict_split

    run = Path(run)
    size = data.DATASETS[cfg.dataset].size
    models = {"teacher": deployable(
        keras.models.load_model(run / "variants" / "teacher.keras", compile=False), size)}
    for s in plan(cfg):
        net = keras.models.load_model(run / "variants" / f"{s.name}.keras", compile=False)
        models[s.name] = deployable(net, size)
        fixed = s.strategy == "crop" or (s.strategy == "filter" and s.member < 2)
        if fixed:
            models[f"{s.name}+view"] = deployable(net, size, s)
    parts, labels = [], None
    names = list(models)
    for i in range(0, len(names), 6):
        p, labels = predict_split({n: models[n] for n in names[i:i + 6]}, cfg.dataset, data_dir)
        parts.append(p)
    np.savez(run / "predictions.npz", names=np.array(names), probs=np.concatenate(parts),
             labels=labels)
    return run / "predictions.npz"
