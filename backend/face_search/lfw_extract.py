"""Extract paired, private LFW features from the checksum-pinned original archive."""

import argparse
import hashlib
import json
import os
import tarfile
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .artifacts import ARCFACE, DETECTOR, HEAD_POSE, LVFACE_B, checked_device
from .domain import DIMENSIONS, Code, Encoder, Mode, Protocol, Upload
from .networks import IResNet100, LVFaceB, RetinaFace, SixDRepNet
from .pose import estimate_pose, pose_issue
from .vision import Vision

ARCHIVE_SHA256 = "055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0"

type Record = tuple[int, int, bytes]


def index_archive(path: Path) -> tuple[list[Record], list[Record], dict[str, int]]:
    """Map each original path to its unique feature row across both extraction runs."""
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the original LFW archive")
    grouped = defaultdict(list)
    seen = set()
    files = {}
    with tarfile.open(path, "r|gz") as source:
        for entry in source:
            if not entry.isfile() or not entry.name.endswith(".jpg"):
                continue
            jpeg = source.extractfile(entry).read()
            key = hashlib.sha256(jpeg).digest()
            files[entry.name.removeprefix("lfw/")] = key
            if key not in seen:
                grouped[entry.name.split("/")[1]].append((key, jpeg))
                seen.add(key)
    if len(seen) != 13231:
        raise ValueError("Unexpected number of unique LFW images")
    # A stable label permutation independent of the neural networks and similarity scores.
    names = sorted(grouped, key=lambda n: hashlib.sha256(("lfw-v1/" + n).encode()).digest())
    primary, extra = [], []
    for label, name in enumerate(names):
        for index, (_, jpeg) in enumerate(sorted(grouped[name])):
            target = primary if index < 4 else extra
            target.append((label, index, jpeg))
    indices = {hashlib.sha256(jpeg).digest(): i for i, (_, _, jpeg) in enumerate(primary + extra)}
    return primary, extra, {name: indices[digest] for name, digest in files.items()}


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    else:
        torch.cuda.synchronize(device)


def _load(args: argparse.Namespace, device: torch.device) -> dict[str, Vision]:
    detector = DETECTOR.load(args.vit, RetinaFace(), device)
    pose = HEAD_POSE.load(args.vit, SixDRepNet(), device)
    encoders = {
        "cnn": (Encoder.ARCFACE, ARCFACE.load(args.cnn, IResNet100(), device)),
        "vit": (Encoder.LVFACE_B, LVFACE_B.load(args.vit, LVFaceB(), device)),
    }
    return {
        name: Vision(detector, encoder, device, b"", model=model, protocol=Protocol.FLIP, pose=pose)
        for name, (model, encoder) in encoders.items()
    }


@torch.inference_mode()
def extract(args: argparse.Namespace) -> None:
    primary, extra, _ = index_archive(args.archive)
    records = extra if args.remainder else primary
    del primary, extra
    device = checked_device(args.device)
    models = _load(args, device)
    shared = models["vit"]
    root = args.output
    root.mkdir(mode=0o700, exist_ok=True, parents=True)
    manifest = {
        "archive": ARCHIVE_SHA256,
        "input_count": len(records),
        "batch": args.batch,
        "device": str(device),
        "torch": str(torch.__version__),
        "weights": [x.sha256 for x in (DETECTOR, HEAD_POSE, ARCFACE, LVFACE_B)],
        "format": 2,
    }
    description = root / "manifest.json"
    if description.exists() and json.loads(description.read_bytes()) != manifest:
        raise ValueError("Use a separate directory for this run")
    description.write_text(json.dumps(manifest, indent=2) + "\n")
    started = perf_counter()
    counts = Counter()
    for block, chunk in enumerate(batched(records, args.batch * 8)):
        path = root / f"block-{block:04}.npz"
        if path.exists():
            continue
        features = {key: np.zeros((len(chunk), DIMENSIONS), np.float32) for key in models}
        status = np.full(len(chunk), "ok", dtype="U32")
        angles = np.full((len(chunk), 2), np.nan, np.float32)
        timing = Counter()
        for batch, rows in enumerate(batched(chunk, args.batch)):
            start = perf_counter()
            decoded = [Vision._decode(Upload(jpeg, "image/jpeg"), False, 0) for _, _, jpeg in rows]
            images, scales, offsets, boxes, scores, points = shared._detect(decoded)
            crops, positions, regions = [], [], []
            for j, image in enumerate(images):
                index = batch * args.batch + j
                indices = shared._face_indices(boxes[j], scores[j], 6)
                if not indices:
                    status[index] = Code.NO_FACE.value
                    continue
                # LFW places the labelled face in the center. This selection is confined
                # to the diagnostic run. The actual capture rules reject multiple faces.
                k = indices[0]
                if len(indices) > 1:
                    found = boxes[j, indices]
                    centers = (found[:, :2] + found[:, 2:]) / 2
                    k = indices[int((centers - 320).square().sum(1).argmin())]
                box = shared._source_box(image, boxes[j, k], scales[j], offsets[j])
                if len(indices) > 1:
                    crop = Code.MULTIPLE_FACES
                else:
                    crop = shared._crop(
                        image, box, scores[j, k], points[j, k], scales[j], offsets[j], decoded[j]
                    )
                if isinstance(crop, Code):
                    status[index] = crop.value
                    landmarks = (points[j, k] - offsets[j]) / scales[j]
                    crop = shared._reference_crop(decoded[j], landmarks)
                    if crop is None:
                        continue
                regions.append((decoded[j], box))
                crops.append(crop)
                positions.append(index)
            if crops:
                estimates = estimate_pose(shared.pose, regions, device).cpu().numpy()
                angles[positions] = estimates
                for i, (yaw, pitch) in zip(positions, estimates, strict=True):
                    issue = pose_issue(float(yaw), float(pitch), Mode.IDENTIFY)
                    if issue and status[i] == "ok":
                        status[i] = issue.value
            _synchronize(device)
            timing["common"] += perf_counter() - start
            if crops:
                for name in ["cnn", "vit"] if batch % 2 else ["vit", "cnn"]:
                    start = perf_counter()
                    vectors = models[name]._encode(crops)
                    features[name][positions] = vectors.cpu().numpy()
                    timing[name] += perf_counter() - start
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as handle:
            np.savez(
                handle,
                labels=[r[0] for r in chunk],
                slots=[r[1] for r in chunk],
                status=status,
                angles=angles,
                seconds=[timing[k] for k in ("common", "cnn", "vit")],
                **features,
            )
        tmp.replace(path)
        counts.update(status.tolist())
        print(
            json.dumps(
                {
                    "done": min((block + 1) * args.batch * 8, len(records)),
                    "total": len(records),
                    "outcomes": counts,
                    "seconds": round(perf_counter() - started, 2),
                    "block_s": {k: round(v, 3) for k, v in timing.items()},
                }
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cnn", type=Path, required=True)
    parser.add_argument("--vit", type=Path, required=True)
    parser.add_argument(
        "--remainder",
        action="store_true",
        help="Extract the remaining BLUFR images into a separate directory",
    )
    parser.add_argument("--batch", type=int, default=16, choices=[4, 8, 16, 32])
    parser.add_argument("--device", required=True, choices=["mps", "cuda:0"])
    args = parser.parse_args()
    os.umask(0o077)
    extract(args)


if __name__ == "__main__":
    main()
