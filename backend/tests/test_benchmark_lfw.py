"""Keep the 1:N evaluation disjoint and check FPIR per search, including ties."""

import numpy as np
import pytest
import torch

from face_search.benchmark_blufr import at_fpir, read_splits
from face_search.benchmark_lfw import Trials, calibrate, cohorts, compare, protocol
from face_search.lfw_extract import index_archive


def test_wrong_lfw_bytes_are_rejected_before_unpacking(tmp_path):
    archive = tmp_path / "lfw.tgz"
    archive.write_bytes(b"bad download")
    with pytest.raises(ValueError, match="original LFW"):
        index_archive(archive)


def test_rejects_changed_protocol_before_parsing_xml(tmp_path):
    for i in range(1, 11):
        for role in ("gallery", "probe"):
            (tmp_path / f"{role}{i}.xml").write_text("not the protocol")
    with pytest.raises(ValueError, match="Unexpected BLUFR"):
        read_splits(tmp_path, {})


def test_split_uses_disjoint_identities_and_query_failures_stay_in_denominator():
    counts = np.tile([1, 2, 3, 4], 8)
    labels = np.repeat(np.arange(len(counts)), counts)
    mask = cohorts(counts)
    all_good = np.ones(len(labels), dtype=bool)
    bad = all_good.copy()
    bad[2] = False
    sides = []
    for partition in (~mask, mask):
        plan = protocol(counts, partition, all_good, bad, 3)
        gallery = set(labels[plan.gallery.ravel()])
        probes = set(labels[plan.probes.ravel()])
        assert len(gallery) == 12 and len(probes - gallery) == 4
        assert not np.intersect1d(plan.gallery, plan.probes).size
        assert len(np.unique(plan.probes)) == len(plan.probes)
        sides.append(gallery | probes)
        assert np.array_equal(plan.usable, bad[plan.probes].all(axis=1))
        for g, t, index in zip(plan.group, plan.truth, plan.probes[:, 0], strict=True):
            if t >= 0:
                assert labels[plan.gallery[g, t]] == labels[index]
            else:
                assert labels[index] not in gallery
    assert not (sides[0] & sides[1])


def test_known_misses_wrong_names_and_outside_searches_are_separate():
    trials = Trials(
        known=np.array([1, 1, 1, 1, 0, 0, 0], bool),
        usable=np.array([1, 1, 1, 0, 1, 1, 0], bool),
        correct=np.array([1, 0, 1, 0, 0, 0, 0], bool),
        mate=np.array([0.45, 0.02, 0.49, 0, 0, 0, 0], np.float32),
        score=np.array([0.45, 0.6, 0.49, 0, 0.51, 0.45, 0], np.float32),
        lead=np.array([0.08, 0.25, 0.01, 0, 0.1, 0.0, 0], np.float32),
    )
    result = trials.metrics(0.45, 0.08)
    assert result["correct"] == result["known_abstained"] == result["wrong_name"] == 1
    assert result["mate_below_tau"] == 1
    assert result["fpir"] == 0.5 and result["fpir_all"] == pytest.approx(1 / 3)
    assert result["fnir_rank1"] == pytest.approx(2 / 3) and result["miss_all_known"] == 0.75
    assert trials.metrics(0.45, 0)["false_positives"] == 1


def test_grid_keeps_tied_outside_scores_together_and_obeys_false_budget():
    scores = np.array([0.5, 0.4, 0.45, 0.45] + [0.15] * 498, np.float32)
    known = np.arange(len(scores)) < 2
    gap = np.array([0.25, 0.2, 0.03, 0.03] + [0.1] * 498, np.float32)
    data = Trials(known, np.ones_like(known), known, scores, scores, gap)
    points = calibrate(data)
    # Only one false name would be within budget, but the two hard negatives are tied.
    assert points["score_only"] == (0.5, 0)
    assert points["joint"] == (0.4, 0.04)
    assert data.metrics(*points["joint"])["correct"] == 2
    assert data.metrics(*points["joint"])["fpir"] == 0
    assert data.metrics(*points["fixed_margin"])["correct"] == 2


def test_gpu_cosines_stay_in_assigned_gallery_and_require_triplet_consistency():
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda:0"
    else:
        pytest.skip("GPU required")
    counts = np.array([4, 4, 4, 4, 3, 3])
    valid = np.ones(counts.sum(), dtype=bool)
    plan = protocol(counts, np.ones(6, dtype=bool), valid, valid, 2, triplets=True)
    labels = np.repeat(np.arange(6), counts)
    vectors = np.eye(6, dtype=np.float32)[labels]
    vectors[3] = vectors[4]  # one frame switches to the other subject
    vectors[16:19] = vectors[8]  # this identity only appears in the other gallery
    vectors[13:16] = [[0, 0, 0, 0.6, 0.8, 0], [0, 0, 0, 0.6, 0, 0.8], [0, 0, 0, 0.6, 0.8, 0]]
    trials = compare(torch.tensor(vectors, device=device), plan)
    assert trials.score.tolist() == pytest.approx([1, 1, 1, 0.6, 0, 0])
    assert trials.correct.tolist() == [False, True, True, True, False, False]
    assert trials.metrics(0.45, 0.08)["correct"] == 2
    assert trials.metrics(0.45, 0.08)["false_positives"] == 0
    assert trials.lead[0] < 0 and trials.lead[3] < 0
    with pytest.raises(ValueError, match="GPU"):
        compare(torch.tensor(vectors), plan)


def test_blufr_score_boundary_and_confidence_budget():
    # 6 outside hits meet the empirical target. One satisfies the stricter check.
    scores = np.array([0.9, 0.4, 0.38, 0.8] + [0.41] * 5 + [0.1] * 1994, np.float32)
    known = np.arange(len(scores)) < 3
    data = Trials(known, np.ones_like(known), known, scores, scores, np.ones_like(scores))
    benchmark = at_fpir(data, 0.003)
    assert benchmark["rank1_dir"] == 1 and benchmark["false_positives"] == 6
    assert benchmark["fpir"] == 0.003
    points = calibrate(data)
    assert points["fixed_margin"] == (0.38, 0.08)
    assert points["guarded"] == (0.9, 0.08)
    assert data.metrics(*points["guarded"])["fpir_95"][1] < 0.003
