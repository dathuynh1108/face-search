"""Host-side metrics for the QMUL-SurvFace and TinyFace MATLAB protocols."""

from collections.abc import Iterator

import numpy as np


def _grid(thresholds: np.ndarray, step: float) -> dict:
    return {
        "minimum": float(thresholds[0]),
        "maximum": float(thresholds[-1]),
        "step": step,
        "points": len(thresholds),
        "accept": "distance < threshold",
        "selection": "first closest observed rate",
    }


def _below(distances: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.sort(distances), thresholds, side="left")


def verification(positive: np.ndarray, negative: np.ndarray) -> dict:
    """SurvFace pair ROC and ten consecutive MAT-order folds for accuracy."""
    for scores in (positive, negative):
        if scores.shape != (5320,) or not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError("Expected 5,320 finite nonnegative distances per class")
    # Use the script's explicit step. Recomputing it from the endpoints via
    # linspace can put 1.0 just below the boundary for exact-distance ties.
    step = 0.001
    offsets = np.arange(900) * step
    thresholds = np.r_[1.1 - 0.9 + offsets, 1.1, 1.1 + 0.9 - offsets[::-1]]
    tp = _below(positive, thresholds)
    fp = _below(negative, thresholds)
    tar = tp / len(positive)
    far = fp / len(negative)
    points = []
    for target in (0.3, 0.1, 0.01, 0.001):
        index = np.argmin(np.abs(far - target))
        points.append(
            {
                "target_far": target,
                "threshold": float(thresholds[index]),
                "far": float(far[index]),
                "tar": float(tar[index]),
                "false_accepts": int(fp[index]),
                "true_accepts": int(tp[index]),
            }
        )

    # The accuracy script counts genuine < threshold and impostor > threshold.
    # A tied negative is neither a false accept on the ROC nor a correct rejection.
    correct = []
    for pos, neg in zip(np.split(positive, 10), np.split(negative, 10), strict=True):
        rejected = len(neg) - np.searchsorted(np.sort(neg), thresholds, side="right")
        correct.append(_below(pos, thresholds) + rejected)
    total = np.sum(correct, axis=0)
    folds = []
    size = (len(positive) + len(negative)) // 10
    for fold, held_out in enumerate(correct, 1):
        index = np.argmax(total - held_out)
        folds.append(
            {
                "fold": fold,
                "threshold": float(thresholds[index]),
                "correct": int(held_out[index]),
                "pairs": size,
                "accuracy": float(held_out[index] / size),
            }
        )
    return {
        "positive_pairs": len(positive),
        "negative_pairs": len(negative),
        "grid": _grid(thresholds, step),
        "points": points,
        "auc": float(np.trapezoid(tar, far)),
        "folds": folds,
        "mean_accuracy": float(np.mean([fold["accuracy"] for fold in folds])),
    }


def _validate_inputs(
    gallery: np.ndarray,
    gallery_ids: np.ndarray,
    probes: np.ndarray,
    probe_ids: np.ndarray,
    extra: np.ndarray,
) -> None:
    for features in (gallery, probes, extra):
        if features.ndim != 2 or not len(features) or features.shape[1] != 512:
            raise ValueError("Expected nonempty 512-dimensional feature matrices")
        for start in range(0, len(features), 8192):
            norms = np.linalg.norm(features[start : start + 8192], axis=1)
            if not np.allclose(norms, 1.0, atol=1e-4):
                raise ValueError("Expected finite unit embeddings")
    if gallery_ids.shape != (len(gallery),) or probe_ids.shape != (len(probes),):
        raise ValueError("Expected one identity per labeled feature")
    if not np.isin(probe_ids, gallery_ids).all():
        raise ValueError("A mated probe identity is missing from the gallery")


def _distances(probes: np.ndarray, *references: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    """Yield Euclidean distance blocks of at most 16M doubles for these protocols."""
    width = sum(map(len, references))
    rows = min(2048, 16_000_000 // width)
    for start in range(0, len(probes), rows):
        block = probes[start : start + rows].astype(np.float64, copy=False)
        query_norms = np.einsum("ij,ij->i", block, block)
        scores = np.empty((len(block), width), dtype=np.float64)
        column = 0
        for features in references:
            for offset in range(0, len(features), 32768):
                ref = features[offset : offset + 32768].astype(np.float64, copy=False)
                out = scores[:, column : column + len(ref)]
                np.matmul(block, ref.T, out=out)
                out *= -2
                out += np.einsum("ij,ij->i", ref, ref)
                out += query_norms[:, None]
                column += len(ref)
        np.maximum(scores, 0, out=scores)
        np.sqrt(scores, out=scores)
        yield start, scores


def _survface_curve(closest: np.ndarray, mates: np.ndarray, ranks: np.ndarray) -> dict:
    thresholds = np.linspace(closest.min(), closest.max(), 1001)
    step = float((thresholds[-1] - thresholds[0]) / 1000)
    false = _below(closest, thresholds)
    fpir = false / len(closest)
    rank1 = _below(mates[ranks == 1], thresholds)
    rank20 = _below(mates[ranks <= 20], thresholds)
    points = []
    for target in (0.3, 0.2, 0.1, 0.01, 0.003):
        index = np.argmin(np.abs(fpir - target))
        points.append(
            {
                "target_fpir": target,
                "threshold": float(thresholds[index]),
                "fpir": float(fpir[index]),
                "false_positives": int(false[index]),
                "correct_rank1": int(rank1[index]),
                "correct_rank20": int(rank20[index]),
                "tpir_rank1": float(rank1[index] / len(mates)),
                "tpir_rank20": float(rank20[index] / len(mates)),
            }
        )
    return {
        "grid": _grid(thresholds, step),
        "points": points,
        "auc_rank1": float(np.trapezoid(rank1 / len(mates), fpir)),
        "auc_rank20": float(np.trapezoid(rank20 / len(mates), fpir)),
        "rank1": float(np.mean(ranks == 1)),
        "rank20": float(np.mean(ranks <= 20)),
    }


def _survface_scores(
    templates: np.ndarray, probes: np.ndarray, targets: np.ndarray, outside: np.ndarray
) -> dict:
    closest = np.empty(len(outside))
    for start, scores in _distances(outside, templates):
        closest[start : start + len(scores)] = scores.min(axis=1)
    mates = np.empty(len(probes))
    ranks = np.empty(len(probes), dtype=np.int64)
    columns = np.arange(len(templates))
    for start, scores in _distances(probes, templates):
        rows = slice(start, start + len(scores))
        ids = targets[rows]
        mate = scores[np.arange(len(scores)), ids]
        mates[rows] = mate
        # MATLAB's ascending stable sort places earlier template columns first on ties.
        earlier = (scores == mate[:, None]) & (columns < ids[:, None])
        ranks[rows] = 1 + (scores < mate[:, None]).sum(axis=1) + earlier.sum(axis=1)
    return _survface_curve(closest, mates, ranks)


def survface(
    gallery: np.ndarray,
    gallery_ids: np.ndarray,
    probes: np.ndarray,
    probe_ids: np.ndarray,
    outside: np.ndarray,
) -> dict:
    """Open-set search over sorted per-identity mean templates, without renormalization."""
    _validate_inputs(gallery, gallery_ids, probes, probe_ids, outside)
    ids, counts = np.unique(gallery_ids, return_counts=True)
    targets = np.searchsorted(ids, probe_ids)
    order = np.argsort(gallery_ids, stable=True)
    starts = np.cumsum(counts) - counts
    templates = np.add.reduceat(gallery[order], starts, axis=0, dtype=np.float64)
    templates /= counts[:, None]
    singles = counts == 1
    result = {
        "gallery_images": len(gallery),
        "gallery_identities": len(ids),
        "mated_probes": len(probes),
        "probe_identities": len(np.unique(probe_ids)),
        "unmated_probes": len(outside),
        "singleton_identities": int(singles.sum()),
        "singleton_mated_probes": int(singles[targets].sum()),
        "template": "mean across photos",
        **_survface_scores(templates, probes, targets, outside),
    }
    if singles.any():
        # construct_template.m uses mean(A). For a 1 x D row it takes the
        # mean over D coordinates and assigns that scalar to the entire row.
        templates[singles] = templates[singles].mean(axis=1, keepdims=True)
        result["matlab_default_mean"] = _survface_scores(templates, probes, targets, outside)
    return result


def tinyface(
    gallery: np.ndarray,
    gallery_ids: np.ndarray,
    probes: np.ndarray,
    probe_ids: np.ndarray,
    distractors: np.ndarray,
) -> dict:
    """TinyFace photo-level CMC and trapezoidal AP, averaged over probes."""
    _validate_inputs(gallery, gallery_ids, probes, probe_ids, distractors)
    first = np.empty(len(probes), dtype=np.int64)
    ap = np.empty(len(probes))
    for start, scores in _distances(probes, gallery, distractors):
        for index, distances in enumerate(scores, start):
            # Only relevant photo ranks change recall. Avoid sorting 157k photos per query.
            relevant = np.flatnonzero(gallery_ids == probe_ids[index])
            ranks = []
            for col in relevant:
                score = distances[col]
                before = np.count_nonzero(distances < score)
                tied_before = np.count_nonzero(distances[:col] == score)
                ranks.append(1 + before + tied_before)
            ranks = np.sort(ranks)
            first[index] = ranks[0]
            hits = np.arange(1, len(ranks) + 1)
            previous = np.ones(len(ranks))
            np.divide(hits - 1, ranks - 1, out=previous, where=ranks > 1)
            ap[index] = np.mean((previous + hits / ranks) / 2)
    correct = {str(k): int((first <= k).sum()) for k in (1, 5, 10, 20)}
    return {
        "gallery_images": len(gallery),
        "gallery_identities": len(np.unique(gallery_ids)),
        "distractors": len(distractors),
        "probes": len(probes),
        "probe_identities": len(np.unique(probe_ids)),
        "map": float(ap.mean()),
        "cmc": {k: count / len(probes) for k, count in correct.items()},
        "correct": correct,
    }
