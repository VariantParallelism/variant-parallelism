"""Checks that need TensorFlow; skipped on edge devices."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
keras = pytest.importorskip("keras")

from variant_parallelism import models, vip  # noqa: E402
from variant_parallelism.aggregate import compress, decompress, scale_factors  # noqa: E402
from variant_parallelism.config import VIPConfig  # noqa: E402
from variant_parallelism.variants import BASELINE, IMAGENET, SMALL  # noqa: E402

# Table II of the paper: millions of multiply-accumulates.
MACS = dict(zip([s.name for s in (BASELINE, *SMALL, *IMAGENET)],
                [300, 10, 17, 27, 40, 54, 71, 112, 17, 30, 47, 69, 95, 125, 196], strict=True))


@pytest.mark.parametrize("spec", [BASELINE, SMALL[0], SMALL[6], IMAGENET[0], IMAGENET[6]],
                         ids=lambda s: s.name)
def test_macs_match_table_2(spec):
    net = models.build_network(spec, 1000 if spec.width == 0.5 else 10, weights=None)
    assert models.count_macs(net) / 1e6 == pytest.approx(MACS[spec.name], abs=1.0)


def test_training_ensemble_equals_runtime_aggregation():
    from variant_parallelism.train import Ensemble

    p = np.random.default_rng(0).dirichlet(np.ones(10) * 0.3, (3, 8)).astype("f4")
    w = scale_factors(SMALL[:3])
    got = keras.ops.convert_to_numpy(Ensemble(2, w)([tf.constant(x) for x in p]))
    total = sum(wi * decompress(*compress(x, 2), 10) for wi, x in zip(w, p, strict=True))
    np.testing.assert_allclose(got, np.exp(total) / np.exp(total).sum(-1, keepdims=True), rtol=1e-5)


@pytest.mark.parametrize("quant", ["float32", "dynamic"])
def test_exported_model_matches_keras(quant):
    from variant_parallelism.export import _float32, to_tflite
    from variant_parallelism.runtime.worker import TFLiteModel

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    try:
        net = models.build_network(SMALL[0], 10, weights=None)
    finally:
        keras.mixed_precision.set_global_policy("float32")
    full = models.deployable(_float32(net), SMALL[0], 32)
    image = np.random.default_rng(0).integers(0, 256, (32, 32, 3), np.uint8)
    lite = TFLiteModel(to_tflite(full, 32, quant))
    assert lite.input_shape == (32, 32, 3) and lite.num_classes == 10
    want = keras.ops.convert_to_numpy(full(image[None].astype("f4")))[0]
    np.testing.assert_allclose(lite(image), want, atol=1e-4 if quant == "float32" else 0.05)


def test_vip_slice_sizes_match_table_1():
    teacher = vip.build_teacher(64, 10, weights=None)
    for index, millions in ((1, 0.12), (3, 3.2), (5, 9.1), (7, 19.8)):
        student = vip.build_student(teacher, index, "s")
        assert student.count_params() / 1e6 == pytest.approx(millions, rel=0.15)
    a, b = vip._backbone(teacher).get_weights()[0], vip._backbone(student).get_weights()[0]
    np.testing.assert_array_equal(a, b)  # students start from the teacher's weights


def test_vip_imbalance_mask():
    y = np.repeat(np.arange(100), 100)
    keep = vip.imbalance_mask(y, 100, member=2, keep=0.7, seed=0)
    focus = (y >= 20) & (y < 30)
    assert keep[focus].all()
    assert keep[~focus].mean() == pytest.approx(0.7, abs=0.02)
    assert not np.array_equal(keep[~focus], vip.imbalance_mask(y, 100, 3, 0.7, 0)[~focus])


def test_vip_plan_covers_the_figures():
    names = [s.name for s in vip.plan(VIPConfig("cifar10", kd_ablation=True))]
    assert len(names) == len(set(names)) == 7 + 5 + 8 + 10 + 7 + 10


def test_distillation_loss_vanishes_for_identical_models():
    net = vip.build_student(vip.build_teacher(64, 10, weights=None), 1, "s")
    t = vip.Trainer(net, net, alpha=0.0)
    z = tf.random.normal([4, 10])
    loss = t.compute_loss(y=tf.one_hot([0, 1, 2, 3], 10), y_pred=tf.concat([z, z], -1))
    assert float(loss) == pytest.approx(0, abs=1e-4)


@pytest.mark.parametrize("strategy,members", [("filter", 5), ("crop", 8)])
def test_vip_views_are_distinct(strategy, members):
    keras.utils.set_random_seed(0)
    x = tf.random.uniform([2, 32, 32, 3], 0, 255)
    views = [vip.view(x, strategy, m).numpy() for m in range(members)]
    assert len({(v.shape, v.tobytes()) for v in views}) == members
