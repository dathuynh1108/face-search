"""Audit released test partitions for image resolution and exact-byte overlap."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .benchmark_qmul import SURVFACE, TINYFACE, protocol, single_reference


def _verification_usage(positive: np.ndarray, negative: np.ndarray) -> dict:
    """Use the same contiguous pair folds as verification(), preserving image reuse."""
    occurrences = defaultdict(list)
    fold_paths = []
    chunks = zip(np.split(positive, 10), np.split(negative, 10), strict=True)
    for fold, (pos, neg) in enumerate(chunks, 1):
        used = set()
        for kind, pairs in (("positive", pos), ("negative", neg)):
            for a, b in pairs:
                used.update((a, b))
                occurrences[min(a, b), max(a, b)].append({"kind": kind, "fold": fold})
        fold_paths.append(used)
    folds = []
    for index, test in enumerate(fold_paths):
        train = set().union(*fold_paths[:index], *fold_paths[index + 1 :])
        folds.append(
            {
                "fold": index + 1,
                "train_paths": len(train),
                "test_paths": len(test),
                "shared_paths": len(train & test),
            }
        )
    return {
        "positive_pairs": len(positive),
        "negative_pairs": len(negative),
        "distinct_paths_used": len(set().union(*fold_paths)),
        "distinct_unordered_pairs": len(occurrences),
        "repeated_unordered_pairs": [rows for rows in occurrences.values() if len(rows) > 1],
        "folds": folds,
    }


def _prefix(path: str) -> str:
    return path.rsplit("/", 1)[-1].split("_", 1)[0]


def _outsider_prefixes(paths: list[str]) -> dict:
    counts = Counter(map(_prefix, paths))
    return {
        "images": len(paths),
        "numeric_prefixes": sum(prefix.isdigit() for prefix in counts),
        "anonymous_prefixes": sum(not prefix.isdigit() for prefix in counts),
        "anonymous_images": sum(n for prefix, n in counts.items() if not prefix.isdigit()),
        "distractors_prefix_images": counts["distractors"],
    }


def _single_usage(z: ZipFile, paths: list[str], labels: tuple[np.ndarray, ...]) -> dict:
    selected = single_reference(z, paths, labels)
    size = len(np.unique(labels[0]))
    gallery = list(map(_prefix, selected[:size]))
    known = list(map(_prefix, selected[size : 2 * size]))
    outside = selected[2 * size :]
    return {
        "images": len(selected),
        "unique_byte_strings": len({hashlib.sha256(z.read(p)).digest() for p in selected}),
        "gallery": len(gallery),
        "known": len(known),
        "matching_prefixes": sum(a == b for a, b in zip(gallery, known, strict=True)),
        "outsiders": _outsider_prefixes(outside),
        "outside_prefixes_in_gallery": len(set(gallery).intersection(map(_prefix, outside))),
    }


def audit(z: ZipFile, task: str) -> dict:
    paths, labels = protocol(z, task)
    groups = {"verification": len(paths)}
    if task != "verification":
        g, p = map(len, labels)
        extra = "outsiders" if task == "survface" else "distractors"
        groups = {"gallery": g, "probes": p, extra: len(paths) - g - p}
    start = 0
    output = {}
    previous = {}
    for group, count in groups.items():
        digests = []
        sides = []
        for path in paths[start : start + count]:
            content = z.read(path)
            digests.append(hashlib.sha256(content).digest())
            with Image.open(BytesIO(content)) as image:
                sides.append(min(image.size))
        unique = set(digests)
        summary = {
            "images": count,
            "unique_byte_strings": len(unique),
            "short_edge_min_median_max_px": [min(sides), float(np.median(sides)), max(sides)],
            "at_least_96_px": sum(x >= 96 for x in sides),
            "overlap": {
                key: {"distinct": len(unique & values), "rows": sum(x in values for x in digests)}
                for key, values in previous.items()
            },
        }
        if group == "gallery":
            gallery_ids = {}
            for x, y in zip(digests, labels[0], strict=True):
                gallery_ids.setdefault(x, set()).add(y)
        if group == "probes":
            summary["rows_with_same_label_gallery_copy"] = sum(
                int(y in gallery_ids.get(x, ())) for x, y in zip(digests, labels[1], strict=True)
            )
        output[group] = summary
        previous[group] = unique
        start += count
    if task == "verification":
        output["pair_usage"] = _verification_usage(*labels)
    elif task == "survface":
        output["outsiders"]["prefixes"] = _outsider_prefixes(paths[g + p :])
        output["single_reference"] = _single_usage(z, paths, labels)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("survface", "tinyface", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for path, sha, tasks in [
        (args.survface, SURVFACE, ["survface", "verification"]),
        (args.tinyface, TINYFACE, ["tinyface"]),
    ]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("Unexpected archive digest")
        with ZipFile(path) as z:
            for task in tasks:
                results[task] = {"archive_sha256": sha, **audit(z, task)}
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
