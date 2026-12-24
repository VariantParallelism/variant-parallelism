"""Keras models for the variants and the MobileNetV2 baseline."""

from __future__ import annotations

import keras
from keras import layers

from .variants import RESIZE_MARGIN, VariantSpec


def _backbone(spec: VariantSpec, weights: str | None) -> keras.Model:
    # Keras ships ImageNet weights per resolution up to 224; larger inputs use the 224 ones.
    base = keras.applications.MobileNetV2(
        input_shape=(spec.resolution, spec.resolution, 3),
        alpha=spec.width,
        include_top=False,
        weights=weights,
    )
    if spec.head_filters is None:
        return base
    # Drop Conv_1 (1280 filters); the variant gets its own, smaller last convolution.
    return keras.Model(base.input, base.get_layer("block_16_project_BN").output, name=base.name)


def build_network(
    spec: VariantSpec, num_classes: int, weights: str | None = "imagenet", dropout: float = 0.1
) -> keras.Model:
    """CNN only: float input in [-1, 1] at the variant's own resolution -> class probabilities.

    The backbone always runs with `training=False`: its BatchNorm layers keep the ImageNet
    statistics even while their scale and offset are fine-tuned, as in the original code.
    """
    base = _backbone(spec, weights)
    inp = keras.Input((spec.resolution, spec.resolution, 3), name="pixels")
    x = base(inp, training=False)
    if spec.head_filters is None:
        x = layers.GlobalAveragePooling2D(name="pool")(x)
        x = layers.Dropout(dropout, name="drop")(x)
    else:
        x = layers.Conv2D(spec.head_filters, 1, name="head_conv")(x)
        x = layers.BatchNormalization(name="head_bn")(x)
        x = layers.ReLU(name="head_relu")(x)
        x = layers.Dropout(dropout, name="drop")(x)
        x = layers.GlobalMaxPooling2D(name="pool")(x)
    # A 1x1 convolution on a 1x1 map, as in the paper; same maths as a dense layer.
    x = layers.Reshape((1, 1, x.shape[-1]), name="to_map")(x)
    x = layers.Conv2D(num_classes, 1, name="classifier")(x)
    x = layers.Flatten(name="logits")(x)
    out = layers.Activation("softmax", dtype="float32", name="probs")(x)
    return keras.Model(inp, out, name=spec.name)


def backbone_of(network: keras.Model) -> keras.Model:
    """The pretrained part of a network (frozen in the first training phase)."""
    return next(layer for layer in network.layers if isinstance(layer, keras.Model))


def deployable(network: keras.Model, spec: VariantSpec, input_size: int) -> keras.Model:
    """Wrap a network with its preprocessing: raw 0..255 square image -> class probabilities.

    Uses a centre crop, so results are deterministic.
    """
    inp = keras.Input((input_size, input_size, 3), name="image")
    side = spec.resolution + RESIZE_MARGIN
    x = layers.Rescaling(1 / 127.5, offset=-1.0)(inp)
    x = layers.Resizing(side, side, interpolation="bilinear")(x)
    x = layers.Cropping2D(RESIZE_MARGIN // 2)(x)
    return keras.Model(inp, network(x, training=False), name=f"{spec.name}_deploy")


def count_macs(model: keras.Model) -> int:
    """Multiply-accumulates of all convolution and dense layers for one image."""
    total = 0
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            total += count_macs(layer)
        elif isinstance(layer, layers.DepthwiseConv2D):
            _, h, w, c = layer.output.shape
            total += h * w * c * layer.kernel_size[0] * layer.kernel_size[1]
        elif isinstance(layer, layers.Conv2D):
            _, h, w, c = layer.output.shape
            total += h * w * c * layer.kernel_size[0] * layer.kernel_size[1] * layer.input.shape[-1]
        elif isinstance(layer, layers.Dense):
            total += layer.units * layer.input.shape[-1]
    return total
