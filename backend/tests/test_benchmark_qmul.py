"""Exercise QMUL input ordering, copy removal and archive integrity without face data."""

from argparse import Namespace
from io import BytesIO
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from face_search.benchmark_qmul import crop, nonoverlapping, run, score
from face_search.qmul_audit import audit


def test_bad_digest_stops_before_gpu_or_zip(tmp_path):
    archive = tmp_path / "broken.zip"
    archive.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="unmodified"):
        run(Namespace(task="tinyface", archive=archive))


def test_rgb_crop_and_invalid_input():
    ok, data = cv2.imencode(".png", np.full((5, 15, 3), [1, 7, 100], np.uint8))
    assert ok
    rgb = crop(data.tobytes())
    assert rgb.shape == (112, 112, 3)
    assert (rgb == [100, 7, 1]).all()
    with pytest.raises(ValueError, match="decode"):
        crop(b"broken")


def test_survface_excludes_overlap_from_both_query_partitions():
    queries, other = nonoverlapping("survface", [b"a", b"a", b"b", b"c", b"b", b"d"], 1, 3)
    assert queries.tolist() == [True, False, True]
    assert other.tolist() == [False, True]


def test_tinyface_keeps_gallery_and_removes_every_copy_from_probes():
    ids = np.array([1, 2]), np.array([1, 1, 2])
    vectors = np.eye(6, 512, dtype=np.float32)
    vectors[2:4] = vectors[0]
    vectors[4] = vectors[0]
    metrics = score("tinyface", vectors, ids, [b"a", b"b", b"a", b"a", b"c", b"d"])
    assert metrics["probes"] == 3
    assert metrics["correct"]["1"] == 2
    reduced = metrics["without_cross_partition_copies"]
    assert reduced["gallery_images"] == 2 and reduced["probes"] == 1
    assert reduced["correct"]["1"] == 0


def test_audit_reports_rows_and_distinct_copies_separately(monkeypatch):
    labels = np.array([1]), np.array([1, 1, 2])
    monkeypatch.setattr("face_search.qmul_audit.protocol", lambda *_: (list("abcde"), labels))
    with ZipFile(BytesIO(), "w") as z:
        for name, value in zip("abcde", [1, 1, 1, 1, 2], strict=True):
            _, image = cv2.imencode(".png", np.full((5, 6, 3), value, dtype=np.uint8))
            z.writestr(name, image.tobytes())
        result = audit(z, "tinyface")
    assert result["probes"]["overlap"]["gallery"] == {"distinct": 1, "rows": 3}
    assert result["probes"]["rows_with_same_label_gallery_copy"] == 2
    assert result["distractors"]["at_least_96_px"] == 0


def test_audit_counts_unordered_repeats_and_distinct_paths_shared_across_folds(monkeypatch):
    positive = np.arange(20).reshape(10, 2)
    negative = np.arange(20, 40).reshape(10, 2)
    negative[9] = negative[7, ::-1]
    negative[0, 0] = positive[1, 0]
    paths = [str(index) for index in range(40)]
    monkeypatch.setattr("face_search.qmul_audit.protocol", lambda *_: (paths, (positive, negative)))
    with ZipFile(BytesIO(), "w") as z:
        _, image = cv2.imencode(".png", np.zeros((5, 6, 3), np.uint8))
        for path in paths:
            z.writestr(path, image.tobytes())
        result = audit(z, "verification")["pair_usage"]
    assert result["distinct_paths_used"] == 37
    assert result["distinct_unordered_pairs"] == 19
    assert result["repeated_unordered_pairs"] == [
        [{"kind": "negative", "fold": 8}, {"kind": "negative", "fold": 10}]
    ]
    assert [fold["shared_paths"] for fold in result["folds"]] == [1, 1, 0, 0, 0, 0, 0, 2, 0, 2]


def test_audit_distinguishes_anonymous_prefix_from_outside_identities(monkeypatch):
    paths = [
        "gallery/7_a.jpg",
        "probes/7_b.jpg",
        "outside/8_a.jpg",
        "outside/distractors_1.jpg",
        "outside/distractors_2.jpg",
    ]
    labels = np.array([1]), np.array([1])
    monkeypatch.setattr("face_search.qmul_audit.protocol", lambda *_: (paths, labels))
    monkeypatch.setattr("face_search.qmul_audit.single_reference", lambda *_: paths[:4])
    with ZipFile(BytesIO(), "w") as z:
        for value, path in enumerate(paths):
            _, image = cv2.imencode(".png", np.full((5, 6, 3), value, dtype=np.uint8))
            z.writestr(path, image.tobytes())
        result = audit(z, "survface")
    original = result["outsiders"]["prefixes"]
    assert original["anonymous_prefixes"] == 1
    assert original["anonymous_images"] == original["distractors_prefix_images"] == 2
    assert original["numeric_prefixes"] == 1
    selected = result["single_reference"]
    assert selected["matching_prefixes"] == 1
    assert selected["outside_prefixes_in_gallery"] == 0
    assert selected["unique_byte_strings"] == 4
    assert selected["outsiders"]["images"] == 2
    assert selected["outsiders"]["numeric_prefixes"] == 1
    assert selected["outsiders"]["anonymous_images"] == 1
