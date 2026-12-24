import numpy as np
import pytest

from variant_parallelism.aggregate import (
    aggregate,
    compress,
    decompress,
    payload_bytes,
    scale_factors,
    topm_accuracy,
)
from variant_parallelism.report import vip_report, vp_markdown, vp_report
from variant_parallelism.variants import IMAGENET, SMALL, get_variant


def test_example_of_figure_4():
    p = np.array([0.001, 0.51, 0.07, 0.4, 0.006, 0.013], "f4")
    val, idx = compress(p, 2)
    assert idx.tolist() == [1, 3]
    np.testing.assert_allclose(decompress(val, idx, 6), [0, 0.51, 0, 0.4, 0, 0])


def test_compress_all_classes_is_lossless():
    p = np.random.default_rng(0).random((7, 10)).astype("f4")
    np.testing.assert_array_equal(decompress(*compress(p, 10), 10), p)


def test_scale_factors_follow_eq_1():
    np.testing.assert_allclose(scale_factors(SMALL[:5]), np.array([96, 128, 160, 192, 224]) / 224)
    mixed = scale_factors([get_variant("v5"), get_variant("vim5")], alpha=2)
    np.testing.assert_allclose(mixed, [1, (0.5 / 0.35) ** 2], rtol=1e-6)


def test_head_filters_follow_table_1():
    assert [s.head_filters for s in SMALL] == [256, 320, 384, 448, 512, 576, 640]
    assert [s.head_filters for s in IMAGENET] == [576, 704, 832, 960, 1088, 1216, 1280]


def test_payload_follows_eq_3():
    assert payload_bytes(1, 100) == 1
    assert payload_bytes(2, 100) == 10
    assert payload_bytes(100, 100) == 400  # sending everything needs no indices
    assert payload_bytes(2, 1000) == 12


def test_aggregation_with_one_survivor_keeps_its_ranking():
    p = np.array([[0.1, 0.7, 0.2]], "f4")
    assert aggregate(p, np.array([0.3])).argmax() == 1


def test_ties_do_not_count_as_hits():
    """Nobody predicted class 9. The Keras rule still reports a top-5 hit."""
    scores = np.zeros((1, 10), "f4")
    scores[0, [3, 4]] = [0.9, 0.5]
    label = np.array([9])
    assert topm_accuracy(scores, label, 5, "keras") == 100
    assert topm_accuracy(scores, label, 5) == 0
    assert topm_accuracy(scores, np.array([4]), 5) == 100
    assert topm_accuracy(scores, np.array([4]), 1) == 0


def _fake_probs(v, n=400, c=10, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, c, n)
    z = rng.normal(size=(v, n, c)) + 1.5 * np.eye(c)[y]
    e = np.exp(z)
    return (e / e.sum(-1, keepdims=True)).astype("f4"), y


def test_vp_report_is_consistent():
    p, y = _fake_probs(3)
    r = vp_report(["v1", "v2", "v3"], p, y, "cifar10", baseline=p[0])
    assert len(r["subsets"]) == 7
    assert r["subsets"]["v1+v2+v3"] == pytest.approx(r["ensemble"]["top1"])
    assert r["k_sweep"][2]["top1"] == pytest.approx(r["ensemble"]["top1"])
    assert r["alive"][1]["best"] == pytest.approx(max(x["top1"] for x in r["single"].values()))
    assert "cifar10" in vp_markdown(r)


def test_vip_report_groups_members():
    names = ["teacher", "s3", "s3-nokd", "s3-crop1", "s3-crop1+view", "s3-crop2", "s3-crop2+view",
             "s3-imbalance1", "s3-imbalance2", "s3-imbalance1-nokd", "s3-imbalance2-nokd"]
    p, y = _fake_probs(len(names))
    r = vip_report(names, p, y, "cifar10")
    assert set(r["ensembles"]) == {"crop", "crop with view", "imbalance", "imbalance without KD"}
    assert all(len(e["members"]) == 2 for e in r["ensembles"].values())
    assert r["slices_no_kd"].keys() == {"s3-nokd"}
