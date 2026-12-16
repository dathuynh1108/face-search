"""Paired open-set 1:N experiments. Only aggregates leave the local feature directory."""

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .artifacts import ARCFACE, DETECTOR, HEAD_POSE, LVFACE_B, checked_device
from .lfw_extract import ARCHIVE_SHA256
from .pose import pose_issue

TARGET_FPIR = 0.003
CURRENT = (0.45, 0.08)
MARGINS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12)
GRID = np.arange(1001, dtype=np.float32) / 1000


def cohorts(counts: np.ndarray) -> np.ndarray:
    """Alternate hash-ordered subjects within each image-count stratum."""
    held_out = np.zeros(len(counts), dtype=bool)
    for count in np.unique(counts):
        held_out[np.flatnonzero(counts == count)[1::2]] = True
    return held_out


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 7) if denominator else None


def _interval(errors: int, total: int) -> list[float] | None:
    """Wilson 95% interval for the single outside probe per unknown identity."""
    if not total:
        return None
    z = 1.959964
    p = errors / total
    center = p + z**2 / (2 * total)
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total)
    return [round(x / (1 + z**2 / total), 7) for x in (center - half, center + half)]


@dataclass
class Trials:
    known: np.ndarray
    usable: np.ndarray
    correct: np.ndarray
    mate: np.ndarray
    score: np.ndarray
    lead: np.ndarray

    def accepted(self, tau: float, delta: float) -> np.ndarray:
        passed = self.usable & (self.score >= np.float32(tau)) & (self.lead > 0)
        return passed & (self.lead >= np.float32(delta))

    def metrics(self, tau: float, delta: float) -> dict:
        passed = self.accepted(tau, delta)
        mates = self.known & self.usable
        guests = ~self.known & self.usable
        known, outside = int(mates.sum()), int(guests.sum())
        correct = int((mates & self.correct & passed).sum())
        wrong = int((mates & ~self.correct & passed).sum())
        false = int((guests & passed).sum())
        return {
            "tau": tau,
            "delta": delta,
            "correct": correct,
            "wrong_name": wrong,
            "known_abstained": known - correct - wrong,
            "false_positives": false,
            "fpir": _rate(false, outside),
            "fpir_95": _interval(false, outside),
            "mate_below_tau": int((mates & (self.mate < np.float32(tau))).sum()),
            "fnir_rank1": _rate(known - correct, known),
            "miss_all_known": _rate(int(self.known.sum()) - correct, int(self.known.sum())),
            "fpir_all": _rate(false, len(self.known) - int(self.known.sum())),
        }

    def summary(self, thresholds: dict) -> dict:
        mates = self.known & self.usable
        guests = ~self.known & self.usable
        return {
            "known_total": int(self.known.sum()),
            "known_usable": int(mates.sum()),
            "outside_total": int((~self.known).sum()),
            "outside_usable": int(guests.sum()),
            "rank1_correct": int((self.correct & mates).sum()),
            "rank1": _rate(int((self.correct & mates).sum()), int(mates.sum())),
            "mate_cosine_median": round(float(np.median(self.mate[mates])), 6)
            if mates.any()
            else None,
            "outside_max_cosine_p99": round(float(np.quantile(self.score[guests], 0.99)), 6)
            if guests.any()
            else None,
            "points": {name: self.metrics(*point) for name, point in thresholds.items()},
        }


def _fit(trials: Trials, margins: tuple[float, ...], *, budget: int) -> tuple[float, float]:
    """Maximize correct Rank-1 decisions under the calibration FPIR budget."""
    outside = trials.usable & ~trials.known
    if not outside.any() or not (trials.usable & trials.known).any():
        raise ValueError("Both usable mated and non-mated searches are required")
    best = None
    for delta in margins:
        eligible = trials.usable & (trials.lead > 0) & (trials.lead >= np.float32(delta))

        fp = _above_grid(trials.score[eligible & outside])
        tp = _above_grid(trials.score[eligible & trials.known & trials.correct])
        wrong = _above_grid(trials.score[eligible & trials.known & ~trials.correct])
        for index in np.flatnonzero(fp <= budget):
            # Prefer fewer false names, then fewer wrong names and a stricter score.
            key = (tp[index], -fp[index], -wrong[index], index, -delta)
            if best is None or key > best[0]:
                best = key, int(index) / 1000, delta
    if best is None or best[0][0] == 0:
        raise ValueError("No useful operating point met the calibration budget")
    return best[1], best[2]


def _above_grid(values: np.ndarray) -> np.ndarray:
    return len(values) - np.searchsorted(np.sort(values), GRID, side="left")


def calibrate(trials: Trials) -> dict:
    negatives = int((trials.usable & ~trials.known).sum())
    budget = math.floor(TARGET_FPIR * negatives)
    points = {
        "current": CURRENT,
        "score_only": _fit(trials, (0.0,), budget=budget),
        "fixed_margin": _fit(trials, (CURRENT[1],), budget=budget),
        "joint": _fit(trials, MARGINS, budget=budget),
    }
    # An additional conservative comparison preserves the live margin. Small cohorts
    # may not support this bound even if no outside search produces a name.
    for cap in range(budget, -1, -1):
        if _interval(cap, negatives)[1] <= TARGET_FPIR:
            points["guarded"] = _fit(trials, (CURRENT[1],), budget=cap)
            break
    return points


@dataclass
class Protocol:
    gallery: np.ndarray
    probes: np.ndarray
    group: np.ndarray
    truth: np.ndarray
    usable: np.ndarray
    enrollment_candidates: int
    enrollment_passed: int

    def describe(self) -> dict:
        return {
            "gallery_size": self.gallery.shape[1],
            "groups": len(self.gallery),
            "enrollment_candidates": self.enrollment_candidates,
            "enrollment_passed": self.enrollment_passed,
            "enrolled": self.gallery.size,
        }


def protocol(
    counts: np.ndarray,
    members: np.ndarray,
    can_enroll: np.ndarray,
    can_query: np.ndarray,
    size: int,
    *,
    triplets: bool = False,
) -> Protocol:
    """One gallery per enrolled subject. Each outsider searches one gallery only."""
    first = np.cumsum(counts) - counts
    eligible = np.flatnonzero(members & (counts >= (4 if triplets else 2)))
    selected = eligible[can_enroll[first[eligible]]]
    complete = len(selected) // size * size
    if complete == 0:
        raise ValueError("Insufficient enrollment candidates")
    owners = selected[:complete]
    gallery = first[owners].reshape(-1, size)
    outsiders = np.flatnonzero(members & (counts == (3 if triplets else 1)))
    probes, group, truth = [], [], []
    for index, owner in enumerate(owners):
        group_id, position = divmod(index, size)
        for slot in range(1, 2 if triplets else counts[owner]):
            probes.append(first[owner] + slot)
            truth.append(position)
            group.append(group_id)
    for index, outsider in enumerate(outsiders):
        probes.append(first[outsider])
        truth.append(-1)
        group.append(index % len(gallery))
    queries = np.asarray(probes)[:, None] + np.arange(3 if triplets else 1)
    return Protocol(
        gallery,
        queries,
        np.asarray(group),
        np.asarray(truth),
        can_query[queries].all(axis=1),
        len(eligible),
        len(selected),
    )


@torch.inference_mode()
def compare(vectors: torch.Tensor, plan: Protocol) -> Trials:
    """Exact GPU cosines. Keep only the best two scores and the mate score per probe."""
    if vectors.device.type not in {"mps", "cuda"}:
        raise ValueError("GPU embeddings required")
    device = vectors.device
    enrolled = vectors.index_select(0, torch.as_tensor(plan.gallery.ravel(), device=device))
    queries = vectors.index_select(0, torch.as_tensor(plan.probes.ravel(), device=device))
    n, frames = plan.probes.shape
    width = plan.gallery.shape[1]
    scores = (queries @ enrolled.T).clamp_(-1, 1).reshape(n, frames, -1, width)
    rows = torch.arange(n, device=device)
    scores = scores[rows, :, torch.as_tensor(plan.group, device=device), :]
    top, leaders = scores.topk(2, dim=-1)
    expected = torch.as_tensor(plan.truth, device=device)
    correct = (leaders[:, :, 0] == expected[:, None]).all(dim=1)
    mate = scores[rows, :, expected.clamp_min(0)].amin(dim=1)
    weakest = top[:, :, 0].amin(dim=1)
    lead = (top[:, :, 0] - top[:, :, 1]).amin(dim=1)
    if frames > 1:
        frames_by_probe = queries.reshape(n, frames, -1)
        pairwise = frames_by_probe @ frames_by_probe.transpose(1, 2)
        stable = (leaders[:, :, 0] == leaders[:, 0:1, 0]).all(dim=1)
        stable &= pairwise.amin(dim=(1, 2)) >= 0.40
        lead.masked_fill_(~stable, -1)
    return Trials(
        plan.truth >= 0,
        plan.usable,
        correct.cpu().numpy(),
        mate.cpu().numpy(),
        weakest.cpu().numpy(),
        lead.cpu().numpy(),
    )


def read_features(root: Path, *, remainder: bool = False) -> tuple[dict, dict, np.ndarray]:
    info = json.loads((root / "manifest.json").read_bytes())
    hashes = [x.sha256 for x in (DETECTOR, HEAD_POSE, ARCFACE, LVFACE_B)]
    if info["archive"] != ARCHIVE_SHA256 or info["format"] != 2 or info["weights"] != hashes:
        raise ValueError("Incompatible feature run")
    columns = {}
    total = math.ceil(info["input_count"] / (info["batch"] * 8))
    for index in range(total):
        with np.load(root / f"block-{index:04}.npz", allow_pickle=False) as block:
            for k in block.files:
                columns.setdefault(k, []).append(block[k])
    data = {k: np.concatenate(v) for k, v in columns.items()}
    n = 4293 if remainder else 8938
    counts = np.bincount(data["labels"])
    if counts.sum() != n or info["input_count"] != n:
        raise ValueError("Incomplete extraction")
    slots = np.arange(n) - np.repeat(np.cumsum(counts) - counts, counts)
    if (
        not np.array_equal(data["labels"], np.repeat(np.arange(len(counts)), counts))
        or not np.array_equal(data["slots"], slots + (4 if remainder else 0))
        or (not remainder and (len(counts) != 5747 or counts.min() != 1 or counts.max() != 4))
    ):
        raise ValueError("Incomplete or misordered extraction")
    valid = np.isfinite(data["angles"]).all(axis=1)
    for name in ("cnn", "vit"):
        if not np.allclose(np.linalg.norm(data[name], axis=1), valid.astype(np.float32), atol=1e-4):
            raise ValueError("Invalid feature matrix")
    return info, data, valid


def _by_yaw(trials: Trials, yaw: np.ndarray, points: dict) -> dict:
    report = {}
    for low, high in ((0, 20), (20, 45), (45, 70), (70, 91)):
        mask = trials.usable & trials.known & (yaw >= low) & (yaw < high)
        if not mask.any():
            continue
        item = {
            "count": int(mask.sum()),
            "median_mate": round(float(np.median(trials.mate[mask])), 6),
            "correct": {},
        }
        for name, (tau, delta) in points.items():
            passed = mask & trials.correct & trials.accepted(tau, delta)
            item["correct"][name] = int(passed.sum())
        report[f"{low}_to_{high}"] = item
    return report


def benchmark(root: Path, device: torch.device) -> dict:
    manifest, data, aligned = read_features(root)
    counts = np.bincount(data["labels"])
    held_out = cohorts(counts)
    query = aligned & (data["status"] == "ok")
    enroll = query & np.array([pose_issue(y, p, None) is None for y, p in data["angles"]])
    report = {
        "manifest": manifest,
        "scoring_device": str(device),
        "target_fpir": TARGET_FPIR,
        "identities": len(counts),
        "assigned_to_test": int(held_out.sum()),
        "aligned": int(aligned.sum()),
        "capture_outcomes": dict(Counter(data["status"].tolist())),
        "stage_seconds": dict(
            zip(
                ["shared", "cnn", "vit"],
                data["seconds"].reshape(-1, 3).sum(0).round(3).tolist(),
                strict=True,
            )
        ),
        "experiments": {},
    }
    runs = [("capture", 7, enroll, query)]
    runs.extend(("aligned", size, aligned, aligned) for size in (7, 100, 500))
    from_capture = {}
    for track, size, can_enroll, can_query in runs:
        section = {}
        report["experiments"][f"{track}_{size}"] = section
        calibration = protocol(counts, ~held_out, can_enroll, can_query, size)
        test = protocol(counts, held_out, can_enroll, can_query, size)
        section["calibration"] = calibration.describe()
        section["held_out"] = test.describe()
        for name in ("cnn", "vit"):
            vectors = torch.as_tensor(data[name], device=device)
            train_trials = compare(vectors, calibration)
            # No holdout examples or scores go into threshold selection.
            points = calibrate(train_trials)
            if track == "capture":
                from_capture[name] = points["fixed_margin"]
            elif size == 7:
                # Transfer a frozen calibration value to ungated stills and triplets.
                points["capture_transfer"] = from_capture[name]
            test_trials = compare(vectors, test)
            section["calibration"][name] = train_trials.summary(points)
            section["held_out"][name] = test_trials.summary(points)
            if track == "aligned" and size == 7:
                section["held_out"][name]["absolute_query_yaw"] = _by_yaw(
                    test_trials, np.abs(data["angles"][test.probes[:, 0], 0]), points
                )
                multiple = protocol(counts, held_out, aligned, aligned, size, triplets=True)
                section.setdefault("three_stills", multiple.describe())[name] = compare(
                    vectors, multiple
                ).summary(points)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cuda:0"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = benchmark(args.features, checked_device(args.device))
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
