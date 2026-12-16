"""Run the ten published BLUFR open-set identification splits on paired LFW features."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch

from .artifacts import checked_device
from .benchmark_lfw import CURRENT, TARGET_FPIR, Protocol, Trials, compare, read_features
from .lfw_extract import index_archive

SPLITS_SHA256 = "f6bae2804aefd60d1c3fcf6192427fae52531bab7597c8b5d3814d84f173fbe1"


def read_splits(root: Path, files: dict[str, int]) -> list[Protocol]:
    """Validate the exact OpenBR protocol bytes before parsing the XML."""
    pairs = [
        ((root / f"gallery{i}.xml").read_bytes(), (root / f"probe{i}.xml").read_bytes())
        for i in range(1, 11)
    ]
    digest = hashlib.sha256()
    for gallery, probe in pairs:
        digest.update(gallery)
        digest.update(probe)
    if digest.hexdigest() != SPLITS_SHA256:
        raise ValueError("Unexpected BLUFR split files")

    def parse(xml):
        parsed = []
        for signature in ElementTree.fromstring(xml):
            name = signature.attrib["name"]
            path = signature[0].attrib["file-name"]
            if len(signature) != 1 or path.split("/")[0] != name or path not in files:
                raise ValueError("Invalid LFW mapping")
            parsed.append((name, files[path]))
        return parsed

    plans = []
    for gallery, probe in pairs:
        references = parse(gallery)
        lookup = {name: i for i, (name, _) in enumerate(references)}
        queries = parse(probe)
        refs = np.asarray([index for _, index in references])
        images = np.asarray([index for _, index in queries])
        if len(lookup) != 1000 or len(refs) != 1000 or np.intersect1d(images, refs).size:
            raise ValueError("Unexpected gallery or gallery/probe overlap")
        truth = np.asarray([lookup.get(name, -1) for name, _ in queries])
        # Preserve every trial, including failure to enroll or extract.
        plans.append(
            Protocol(
                refs[None, :],
                images[:, None],
                np.zeros(len(images), dtype=int),
                truth,
                np.ones(len(images), dtype=bool),
                len(refs),
                len(refs),
            )
        )
    return plans


def at_fpir(trials: Trials, target: float) -> dict:
    """A within-split ROC operating point. Never export this as a runtime policy."""
    negative = trials.score[~trials.known]
    budget = math.floor(len(negative) * target)
    boundary = np.sort(negative)[-(budget + 1)]
    cutoff = np.nextafter(boundary, np.float32(np.inf))
    result = trials.metrics(float(cutoff), 0.0)
    return {
        "tau": float(cutoff),
        "fpir": result["fpir"],
        "false_positives": result["false_positives"],
        "correct": result["correct"],
        "wrong_name": result["wrong_name"],
        "rank1_dir": result["correct"] / int(trials.known.sum()),
        "fnir_mate": result["mate_below_tau"] / int(trials.known.sum()),
    }


def _statistics(values: list[float]) -> dict:
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    return {"mean": mean, "sample_sd": sd, "mean_minus_sd": mean - sd}


def _outside_errors(trials: Trials, labels: np.ndarray, tau: float) -> dict:
    outside = trials.accepted(tau, CURRENT[1]) & ~trials.known
    counts = Counter(labels[outside].tolist())
    return {
        "false_positives": int(outside.sum()),
        "distinct_outside_labels": len(counts),
        "most_per_outside_label": max(counts.values(), default=0),
    }


def evaluate(archive: Path, primary: Path, extra: Path, splits: Path, device: torch.device) -> dict:
    head, tail, files = index_archive(archive)
    plans = read_splits(splits, files)
    first, a, va = read_features(primary)
    second, b, vb = read_features(extra, remainder=True)
    for rows, data in ((head, a), (tail, b)):
        if not all(
            label == x and slot == y
            for (label, slot, _), x, y in zip(rows, data["labels"], data["slots"], strict=True)
        ):
            raise ValueError("Feature rows disagree with the original file order")
    valid = np.concatenate((va, vb))
    labels = np.concatenate((a["labels"], b["labels"]))
    del head, tail
    report = {
        "archives": [first, second],
        "scoring_device": str(device),
        "split_sha256": SPLITS_SHA256,
        "files": len(files),
        "distinct_images": len(valid),
        "aligned": int(valid.sum()),
        "stage_seconds": dict(
            zip(
                ["shared", "cnn", "vit"],
                np.concatenate((a["seconds"], b["seconds"]))
                .reshape(-1, 3)
                .sum(0)
                .round(3)
                .tolist(),
                strict=True,
            )
        ),
        "results": {},
    }
    for model in ("cnn", "vit"):
        vectors = torch.as_tensor(np.concatenate((a[model], b[model])), device=device)
        outcomes = []
        for index, split in enumerate(plans, 1):
            trials = compare(vectors, split)
            no_probe = ~valid[split.probes.ravel()]
            no_ref = trials.known & ~valid[split.gallery[0, split.truth.clip(min=0)]]
            trials.correct[no_probe | no_ref] = False
            # A missing feature must never win or produce a false positive.
            trials.lead[no_probe] = -1
            trials.score[no_probe] = -1
            trials.mate[no_probe | no_ref] = -1
            current = trials.metrics(*CURRENT)
            probe_labels = labels[split.probes[:, 0]]
            outcomes.append(
                {
                    "split": index,
                    "known": int(trials.known.sum()),
                    "outside": int((~trials.known).sum()),
                    "failed_gallery": int((~valid[split.gallery]).sum()),
                    "failed_probes": int(no_probe.sum()),
                    "rank1": int(trials.correct.sum()) / int(trials.known.sum()),
                    "at_1pct": at_fpir(trials, 0.01),
                    "at_0.3pct": at_fpir(trials, TARGET_FPIR),
                    "outside_errors_current": _outside_errors(trials, probe_labels, CURRENT[0]),
                    "outside_errors_tau_0.379": _outside_errors(trials, probe_labels, 0.379),
                    "current": {
                        "rank1_dir": current["correct"] / int(trials.known.sum()),
                        "fpir": current["fpir"],
                        "false_positives": current["false_positives"],
                        "correct": current["correct"],
                        "wrong_name": current["wrong_name"],
                    },
                }
            )
        report["results"][model] = {
            "rank1": _statistics([r["rank1"] for r in outcomes]),
            **{
                name: {
                    key: _statistics([r[name][key] for r in outcomes])
                    for key in outcomes[0][name]
                    if key in ("rank1_dir", "fpir", "tau", "fnir_mate")
                }
                for name in ("at_1pct", "at_0.3pct", "current")
            },
            "trials": outcomes,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "primary", "extra", "splits", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cuda:0"], required=True)
    args = parser.parse_args()
    report = evaluate(
        args.archive, args.primary, args.extra, args.splits, checked_device(args.device)
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
