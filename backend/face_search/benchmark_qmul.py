"""Score the released QMUL test crops on MPS or CUDA without exporting embeddings."""

import argparse
import hashlib
import json
import os
from io import BytesIO
from itertools import batched
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import scipy
import torch
from scipy.io import loadmat
from torch import nn

from .artifacts import ARCFACE, LVFACE_B, checked_device
from .domain import Encoder, Protocol
from .networks import IResNet100, LVFaceB
from .vision import Vision

SURVFACE = "2fbb0876bc4761217c6de5576905e2524b8ca50ad7905720a5b4b378a0ff8e13"
TINYFACE = "4747c20c5bfd71c29f0eda156fc3a40c1c13c62ddba41297c3a9c28c0bd2bb44"
VERIFY = "QMUL-SurvFace/Face_Verification_Test_Set/"
IDENTIFY = "QMUL-SurvFace/Face_Identification_Test_Set/"
TINY = "tinyface/Testing_Set/"


def protocol(z: ZipFile, task: str) -> tuple[list[str], tuple[np.ndarray, ...]]:
    """Follow the released MAT row order. Unlabelled distractors may be permuted."""

    def mat(path):
        return loadmat(BytesIO(z.read(path + ".mat")), simplify_cells=True)

    def images(directory):
        return sorted(p for p in z.namelist() if p.startswith(directory) and p.endswith(".jpg"))

    if task == "verification":
        paths = images(VERIFY + "verification_images/")
        indices = {p.rsplit("/", 1)[1]: i for i, p in enumerate(paths)}
        pairs = []
        for kind in ("positive_pairs_names", "negative_pairs_names"):
            entries = mat(VERIFY + kind)[kind]
            pairs.append(np.array([[indices[a], indices[b]] for a, b in entries]))
        if len(paths) != 10051 or any(p.shape != (5320, 2) for p in pairs):
            raise ValueError("Unexpected verification split")
        return paths, tuple(pairs)

    if task == "tinyface":
        root = TINY
        gallery, probes, other = "Gallery_Match/", "Probe/", "Gallery_Distractor/"
        g, p = "gallery_match", "probe"
        expected = (4443, 3728, 153428)
    else:
        root = IDENTIFY
        gallery, probes, other = "gallery/", "mated_probe/", "unmated_probe/"
        g, p = "gallery", "mated_probe"
        expected = (60294, 60423, 121736)
    gallery_rows = mat(root + g + "_img_ID_pairs")
    query_rows = mat(root + p + "_img_ID_pairs")
    refs = [root + gallery + f for f in gallery_rows["gallery_set"]]
    queries = [root + probes + f for f in query_rows[p + "_set"]]
    distractors = images(root + other)
    if (len(refs), len(queries), len(distractors)) != expected:
        raise ValueError("Unexpected identification split")
    labels = (gallery_rows["gallery_ids"], query_rows[p + "_ids"])
    return refs + queries + distractors, tuple(x.astype(np.int64) for x in labels)


def crop(jpeg: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode a test image")
    return cv2.cvtColor(
        cv2.resize(bgr, (112, 112), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB
    )


def single_reference(z, paths, labels):
    """Custom one-photo galleries, with equal weight per registered subject."""

    def order(path):
        return hashlib.sha256(("single-v1/" + str(path)).encode()).digest()

    a, b = labels
    end = len(a) + len(b)
    gallery, probes, outside = {}, {}, {}
    for path, label in sorted(zip(paths[: len(a)], a, strict=True), key=lambda x: order(x[0])):
        gallery.setdefault(label, path)
    for path, label in sorted(zip(paths[len(a) : end], b, strict=True), key=lambda x: order(x[0])):
        probes.setdefault(label, path)
    people = sorted(gallery, key=order)
    if len(people) != 3000 or set(gallery) != set(probes):
        raise ValueError("Unexpected registered identities")
    enrolled = [gallery[i] for i in people]
    known = [probes[i] for i in people]
    seen = {hashlib.sha256(z.read(p)).digest() for p in enrolled + known}
    for path in sorted(paths[end:], key=order):
        label = path.split("/")[-1].split("_")[0]
        if label in outside:
            continue
        digest = hashlib.sha256(z.read(path)).digest()
        if digest not in seen:
            outside[label] = path
            seen.add(digest)
    return enrolled + known + list(outside.values())


def single_scores(vectors, device):
    from .benchmark_lfw import CURRENT, compare
    from .benchmark_lfw import Protocol as TrialPlan

    guests = len(vectors) - 6000
    plan = TrialPlan(
        np.arange(3000).reshape(3, 1000),
        np.arange(3000, len(vectors))[:, None],
        np.r_[np.arange(3000) // 1000, np.arange(guests) % 3],
        np.r_[np.arange(3000) % 1000, np.full(guests, -1)],
        np.ones(3000 + guests, dtype=bool),
        3000,
        3000,
    )
    trials = compare(torch.as_tensor(vectors, device=device), plan)
    return {
        **plan.describe(),
        **trials.summary(
            {
                "fixed": CURRENT,
                "lower_score": (0.379, 0.08),
                "without_margin": (0.45, 0.0),
            }
        ),
    }


def nonoverlapping(task, digests, gallery_size, probe_size):
    """Remove ambiguous cross-partition queries for a separate sensitivity analysis."""
    end = gallery_size + probe_size
    probes = digests[gallery_size:end]
    others = digests[end:]
    competing = digests[:gallery_size] if task == "tinyface" else others
    collisions = set(probes).intersection(competing)
    return (
        np.array([x not in collisions for x in probes]),
        np.array([x not in collisions for x in others]),
    )


def score(task, features, labels, digests):
    from . import qmul_metrics

    a, b = labels
    if task == "verification":
        distances = [np.linalg.norm(features[x[:, 0]] - features[x[:, 1]], axis=1) for x in (a, b)]
        return qmul_metrics.verification(*distances)
    gallery, queries, outside = np.split(features, [len(a), len(a) + len(b)])
    metric = qmul_metrics.tinyface if task == "tinyface" else qmul_metrics.survface
    full = metric(gallery, a, queries, b, outside)
    keep, extra = nonoverlapping(task, digests, len(a), len(b))
    full["without_cross_partition_copies"] = metric(
        gallery, a, queries[keep], b[keep], outside if extra.all() else outside[extra]
    )
    return full


@torch.inference_mode()
def run(args):
    sha = TINYFACE if args.task == "tinyface" else SURVFACE
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError("Expected the original, unmodified benchmark ZIP")
    device = checked_device(args.device)
    if args.device == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise ValueError("Disable CPU fallback")
    weights = {
        "cnn": (Encoder.ARCFACE, ARCFACE, IResNet100, args.cnn),
        "vit": (Encoder.LVFACE_B, LVFACE_B, LVFaceB, args.vit),
    }
    result = {
        "task": args.task,
        "archive_sha256": sha,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "Apple MPS",
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "batch": args.batch,
        "protocol": "flip",
        "precision": "float32",
        "input": "Released crops, bilinear resize to 112x112 RGB, no detector or gates",
        "models": {},
    }
    with ZipFile(args.archive) as z:
        paths, labels = protocol(z, args.task)
        if args.task == "single":
            paths = single_reference(z, paths, labels)
        result["images"] = len(paths)
        digests = []
        pixel_digest = hashlib.sha256()
        for name, (model, checkpoint, network, directory) in weights.items():
            encoder = checkpoint.load(directory, network(), device)
            vision = Vision(
                nn.Identity(), encoder, device, b"", model=model, protocol=Protocol.FLIP
            )
            vectors = np.empty((len(paths), 512), dtype=np.float32)
            start = perf_counter()
            offset = 0
            for batch, group in enumerate(batched(paths, args.batch)):
                content = [z.read(p) for p in group]
                if name == "cnn" and args.task != "verification":
                    digests.extend(hashlib.sha256(data).digest() for data in content)
                rgb = np.stack([crop(data) for data in content])
                if name == "cnn":
                    pixel_digest.update(rgb)
                tensor = torch.from_numpy(rgb).to(device, torch.float32).permute(0, 3, 1, 2)
                vectors[offset : offset + len(group)] = (
                    vision._encode(list(tensor.unbind())).cpu().numpy()
                )
                offset += len(group)
                if batch == 0 or offset % (args.batch * 100) == 0 or offset == len(paths):
                    print(name, offset, len(paths), round(perf_counter() - start, 2), flush=True)
            print("Scoring", name, flush=True)
            if args.task == "single":
                metrics = single_scores(vectors, device)
            else:
                metrics = score(args.task, vectors, labels, digests)
            result["models"][name] = {"sha256": checkpoint.sha256, "metrics": metrics}
            del encoder, vision, vectors
    result["rgb_sha256"] = pixel_digest.hexdigest()
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["verification", "tinyface", "survface", "single"])
    for field in ("archive", "cnn", "vit", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--device", required=True, choices=["mps", "cuda:0"])
    parser.add_argument("--batch", type=int, default=32)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
