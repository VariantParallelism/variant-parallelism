"""Import variants from SavedModels written by the original (2021-2023) TensorFlow code.

Only the variable file is read; the old graph and its custom layers are not needed.
"""

from __future__ import annotations

import re
from pathlib import Path

import keras
import tensorflow as tf

from .models import backbone_of, build_network
from .variants import VariantSpec

_VARS_PER_BACKBONE = 255  # MobileNetV2 without Conv_1
_SUFFIX = "/.ATTRIBUTES/VARIABLE_VALUE"


def _weight_order(layer) -> list:
    """Variables of a layer in the order Keras 2 saved them."""
    return [*layer.trainable_weights, *layer.non_trainable_weights]


def import_ensemble(saved_model: str | Path, specs: list[VariantSpec],
                    num_classes: int) -> dict[str, keras.Model]:
    """`specs` must list the variants in the order of `input_shapes` in the old config."""
    reader = tf.train.load_checkpoint(str(Path(saved_model) / "variables" / "variables"))
    shapes = reader.get_variable_to_shape_map()

    heads: dict[int, dict[str, str]] = {}
    for key in shapes:
        m = re.fullmatch(rf"layer_with_weights-(\d+)/(\w+){re.escape(_SUFFIX)}", key)
        if m:
            heads.setdefault(int(m[1]), {})[m[2]] = key

    def find_head(kernel_shape, extra=()):
        """First unused layer with this kernel shape."""
        for i in sorted(heads):
            k = heads[i].get("kernel")
            if k and shapes[k] == list(kernel_shape):
                return i
        raise ValueError(f"no layer with kernel {kernel_shape} in {saved_model}")

    out = {}
    for pos, spec in enumerate(specs):
        net = build_network(spec, num_classes, weights=None)
        slot = pos * _VARS_PER_BACKBONE
        for layer in backbone_of(net).layers:
            for var in _weight_order(layer):
                value = reader.get_tensor(f"variables/{slot}{_SUFFIX}")
                var.assign(value)
                slot += 1
        if slot != (pos + 1) * _VARS_PER_BACKBONE:
            raise ValueError(f"backbone of {spec.name} does not match the checkpoint")

        conv = net.get_layer("head_conv")
        i = find_head(conv.kernel.shape)
        conv.kernel.assign(reader.get_tensor(heads[i]["kernel"]))
        conv.bias.assign(reader.get_tensor(heads.pop(i)["bias"]))
        # The head's BatchNorm is the next one with the right width.
        j = next(j for j in sorted(heads) if "moving_mean" in heads[j]
                 and shapes[heads[j]["gamma"]] == [spec.head_filters])
        bn, entry = net.get_layer("head_bn"), heads.pop(j)
        for name, var in (("gamma", bn.gamma), ("beta", bn.beta),
                          ("moving_mean", bn.moving_mean),
                          ("moving_variance", bn.moving_variance)):
            var.assign(reader.get_tensor(entry[name]))
        cls = net.get_layer("classifier")
        i = find_head(cls.kernel.shape)
        cls.kernel.assign(reader.get_tensor(heads[i]["kernel"]))
        cls.bias.assign(reader.get_tensor(heads.pop(i)["bias"]))
        out[spec.name] = net
    return out
