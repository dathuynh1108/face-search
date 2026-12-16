"""Numerical checks against the QMUL scripts' comparison, tie and ranking rules."""

import json

import numpy as np
import pytest

from face_search.qmul_metrics import survface, tinyface, verification


def test_verification_holds_out_contiguous_folds_and_selects_first_nearest_roc_point():
    positive = np.full(5320, 0.4005)
    positive[:532] = 0.8005
    result = verification(positive, np.full(5320, 0.95))
    # Only training without the first fold misses the difficult positives.
    assert result["folds"][0]["threshold"] == pytest.approx(0.401)
    assert result["folds"][0]["correct"] == 532
    for fold in result["folds"][1:]:
        assert fold["threshold"] == pytest.approx(0.801)
        assert fold["correct"] == 1064
    assert result["mean_accuracy"] == pytest.approx(0.95)
    assert result["grid"]["points"] == 1801
    assert result["auc"] == pytest.approx(1)
    # The FAR jumps from zero to one. The first zero-FAR cutoff also rejects all mates.
    for point in result["points"]:
        assert point["threshold"] == pytest.approx(0.2)
        assert point["far"] == point["tar"] == 0
    json.dumps(result, allow_nan=False)


def test_verification_negative_equality_is_neither_roc_hit_nor_correct_rejection():
    negative = np.full(5320, 1.9)
    negative[0] = 1.0
    result = verification(np.full(5320, 0.9995), negative)
    assert result["folds"][0]["threshold"] == 1
    assert result["folds"][0]["correct"] == 1063
    assert result["points"][-1]["false_accepts"] == 1
    assert result["points"][-1]["threshold"] == pytest.approx(1.001)
    assert result["points"][-1]["true_accepts"] == 5320


def test_survface_ranks_ties_by_sorted_template_id_and_counts_all_mated_probes():
    # All wrong templates tie. The three ground truths are ranked 1, 20 and 21.
    basis = np.eye(512, dtype=np.float32)
    ids = np.arange(21)
    gallery = np.repeat(basis[:21], 2, axis=0)
    worst = -basis[:21].sum(axis=0) / np.sqrt(np.float32(21))
    outside = np.stack([basis[0], basis[21], basis[21], *([worst] * 7)])
    result = survface(
        gallery[::-1],
        np.repeat(ids, 2)[::-1],
        basis[[0, 0, 0]],
        np.array([0, 19, 20]),
        outside,
    )
    assert result["gallery_identities"] == 21
    assert result["grid"]["points"] == 1001
    assert result["rank1"] == pytest.approx(1 / 3)
    assert result["rank20"] == pytest.approx(2 / 3)
    points = {point["target_fpir"]: point for point in result["points"]}
    assert list(points) == [0.3, 0.2, 0.1, 0.01, 0.003]
    assert points[0.3]["fpir"] == 0.3
    assert points[0.3]["correct_rank1"] == 1
    assert points[0.3]["correct_rank20"] == 2
    assert points[0.3]["tpir_rank20"] == pytest.approx(2 / 3)
    assert points[0.1]["tpir_rank20"] == pytest.approx(1 / 3)
    assert points[0.003]["threshold"] == 0
    assert points[0.003]["tpir_rank1"] == 0
    # Strict inequality excludes the seven most distant outsiders even at the last grid point.
    assert result["auc_rank20"] == pytest.approx(0.5 * 0.1 / 3 + 0.2 * 0.5)
    json.dumps(result, allow_nan=False)


def test_survface_photo_mean_preserves_template_length_and_reports_scalar_expansion():
    basis = np.eye(512, dtype=np.float32)
    result = survface(
        np.stack([basis[0], basis[1], basis[2]]),
        np.array([1, 1, 2]),
        basis[[2]],
        np.array([2]),
        basis[[0, 2, 3]],
    )
    assert result["singleton_identities"] == result["singleton_mated_probes"] == 1
    assert result["grid"]["minimum"] == 0
    assert result["grid"]["maximum"] == pytest.approx(np.sqrt(1.5))
    literal = result["matlab_default_mean"]
    assert literal["grid"]["minimum"] == pytest.approx(np.sqrt(0.5))
    assert literal["grid"]["maximum"] == pytest.approx(np.sqrt(1 - 1 / 512))


def test_tinyface_counts_photos_and_integrates_precision_before_and_after_each_hit():
    basis = np.eye(512, dtype=np.float32)
    gallery = np.stack([0.8 * basis[0] + 0.6 * basis[1], basis[0], basis[1]])
    distractors = np.stack([0.6 * basis[0] + 0.8 * basis[1]])
    result = tinyface(gallery, np.array([1, 2, 1]), basis[[0]], np.array([1]), distractors)
    # The relevant photos have ranks 2 and 4, with one distractor at rank 3.
    assert result["map"] == pytest.approx((0 + 1 / 2 + 1 / 3 + 2 / 4) / 4)
    assert result["cmc"] == {"1": 0, "5": 1, "10": 1, "20": 1}
    assert result["probe_identities"] == 1
    assert result["gallery_identities"] == 2
    json.dumps(result, allow_nan=False)


def test_tinyface_stable_gallery_order_and_probe_weighting():
    basis = np.eye(512, dtype=np.float32)
    result = tinyface(
        basis[[0, 0]], np.array([9, 1]), basis[[0, 0, 0]], np.array([9, 9, 1]), basis[[0]]
    )
    assert result["correct"]["1"] == 2
    assert result["cmc"]["1"] == pytest.approx(2 / 3)
    assert result["map"] == pytest.approx((1 + 1 + 0.25) / 3)


def test_invalid_distances_and_missing_true_match_are_rejected():
    with pytest.raises(ValueError, match="distances"):
        verification(np.zeros(5319), np.zeros(5320))
    with pytest.raises(ValueError, match="distances"):
        verification(np.zeros(5320), np.full(5320, np.nan))
    x = np.eye(1, 512, dtype=np.float32)
    for metric in (survface, tinyface):
        with pytest.raises(ValueError, match="missing"):
            metric(x, np.array([1]), x, np.array([9]), x)
