"""Exercise the manual Identify pipeline on original images and report only counts and timing."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import batched
from pathlib import Path
from time import perf_counter
from uuid import UUID
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from .artifacts import ARCFACE, DETECTOR, HEAD_POSE, LVFACE_B, checked_device
from .benchmark_lfw import cohorts, protocol
from .benchmark_qmul import SURVFACE, VERIFY
from .benchmark_vision import _bench, _sync, _timings
from .calibration import FRAME_COUNT, Policies
from .domain import (
    ENCODER,
    GATES_SHA256,
    PIPELINE_ID,
    POSE_FILTER,
    PROTOCOL,
    Encoder,
    Face,
    Mode,
    PoseFilter,
    Protocol,
    Snapshot,
    Template,
    Upload,
)
from .lfw_extract import ARCHIVE_SHA256, index_archive
from .live import LiveSession
from .matching import Matcher
from .networks import IResNet100, LVFaceB, RetinaFace, SixDRepNet
from .vision import Vision


class Capture(Vision):
    """Count stage entries while retaining the serving implementation."""

    def _reference_crop(self, decoded, points):
        self.aligned += 1
        return super()._reference_crop(decoded, points)

    def _screen_and_encode(self, crops, regions, mode):
        self.pose_checked += len(crops)
        return super()._screen_and_encode(crops, regions, mode)

    def process_batch(self, uploads, counts, webcam):
        self.aligned = self.pose_checked = 0
        faces = self.process(uploads, webcam=webcam, mode=Mode.IDENTIFY)
        counts["inputs"] += len(uploads)
        counts["alignment_attempted"] += self.aligned
        counts["pose_checked"] += self.pose_checked
        counts.update("encoded" if isinstance(f, Face) else f.value for f in faces)
        return faces


def webcam_upload(data: bytes) -> Upload:
    """Transcode mixed-format test crops as webcam JPEGs without changing dimensions."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode a test crop")
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("Could not prepare a webcam JPEG")
    return Upload(encoded.tobytes(), "image/jpeg")


def tiny_inputs(vision, archive):
    """Observe early exits on the deterministic first 768 SurvFace images by path hash."""
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SURVFACE:
            raise ValueError("Unexpected SurvFace archive")
    outcomes = Counter()
    with ZipFile(archive) as z:
        files = [x for x in z.namelist() if x.startswith(VERIFY) and x.endswith(".jpg")]
        paths = sorted(files, key=lambda x: hashlib.sha256(x.encode()).digest())[:768]
        for row in batched(paths, 3):
            uploads = [webcam_upload(z.read(path)) for path in row]
            vision.process_batch(uploads, outcomes, True)
    return dict(outcomes)


def live_timing(vision, matcher, snapshot, jpeg):
    """Time the steady path through track association and a cached gallery decision."""
    session = LiveSession(Mode.IDENTIFY)
    cached = Snapshot(snapshot.revision, snapshot.expires_at, None)
    latency = []
    for i in range(120):
        _sync(vision.device)
        start = perf_counter()
        observations = vision.live(jpeg, recognize=True)
        # The first comparison happens only after a complete track window.
        result = session.update(observations, matcher, snapshot if i < FRAME_COUNT else cached)
        _sync(vision.device)
        elapsed = (perf_counter() - start) * 1000
        if i >= 20:
            if len(result["faces"]) != 1 or result["faces"][0]["status"] != "match":
                raise ValueError("Expected a steady single-track replay")
            latency.append(elapsed)
    return {"warmup": 20, "gallery": 7, "repeated_reference": True, "wall_ms": _timings(latency)}


def classify(response, expected: UUID | None) -> str:
    if response["status"] == "match":
        winner = UUID(response["candidate"]["person_id"])
        return "correct" if winner == expected else "false_name"
    if response["status"] == "retry":
        return "retry_" + response["reason"]
    return response["status"]


def identify(vision, archive, policy, timing, comparison=None):
    primary, _, _ = index_archive(archive)
    counts = np.bincount([label for label, _, _ in primary])
    held_out = cohorts(counts)
    first = np.cumsum(counts) - counts
    enrollment, stats = {}, Counter()
    accepted = np.zeros(len(primary), dtype=bool)
    uploads = [Upload(jpeg, "image/jpeg") for _, _, jpeg in primary]
    for index in first[held_out & (counts >= 4)]:
        (sample,) = vision.process_batch([uploads[index]], stats, False)
        if isinstance(sample, Face):
            key = UUID(int=int(index) + 1)
            enrollment[index] = Template(key, "subject", key, sample.embedding.cpu().numpy())
            accepted[index] = True
    print("Enrollment", dict(stats), flush=True)
    plan = protocol(counts, held_out, accepted, np.ones_like(accepted), 7, triplets=True)
    galleries = [
        Snapshot(i, None, [enrollment[j] for j in refs]) for i, refs in enumerate(plan.gallery)
    ]
    matcher = Matcher(vision.device, policy)
    alternate = Matcher(vision.device, comparison) if comparison else None
    changed = {"known": Counter(), "outside": Counter()}
    frames, decisions = Counter(), {"known": Counter(), "outside": Counter()}
    for indices, group, truth in zip(plan.probes, plan.group, plan.truth, strict=True):
        samples = vision.process_batch([uploads[i] for i in indices], frames, True)
        snapshot = galleries[group]
        response = matcher.decide(Mode.IDENTIFY, samples, snapshot)
        kind = "known" if truth >= 0 else "outside"
        expected = snapshot.templates[truth].person_id if truth >= 0 else None
        decisions[kind][classify(response, expected)] += 1
        if alternate is not None:
            second = alternate.decide(Mode.IDENTIFY, samples, snapshot)
            changed[kind][classify(second, expected)] += 1
    metrics = {
        **plan.describe(),
        "enrollment": dict(stats),
        "query_frames": dict(frames),
        "decisions": {k: dict(v) for k, v in decisions.items()},
    }
    if comparison is not None:
        other = comparison.require(Mode.IDENTIFY, [1] * 7)
        metrics["comparison"] = {
            "rule": {"tau": other.tau, "delta": other.delta, "rho": other.rho},
            "decisions": {k: dict(v) for k, v in changed.items()},
        }
    if timing:
        # Fully accepted, distinct inputs isolate compute from the frequency of early exits.
        ready = [uploads[i] for i in list(enrollment)[:12]]
        if len(ready) != 12:
            raise ValueError("Insufficient usable images for timing")
        timing_runs = {}
        for width, webcam in [(1, False), (3, True)]:
            clips = [list(row) for row in batched(ready, width)]
            timing_runs[str(width)] = _bench(
                vision, clips, webcam=webcam, attempts=100, warmup=20, repetitions=1
            )
        metrics["timing"] = timing_runs
        metrics["live_replay"] = live_timing(
            vision, matcher, galleries[0], uploads[plan.gallery[0, 0]]
        )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lfw", "models", "policy", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--survface", type=Path)
    parser.add_argument("--comparison-policy", type=Path)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--device", choices=("mps", "cuda:0"), required=True)
    args = parser.parse_args()
    if PROTOCOL != Protocol.FLIP or POSE_FILTER != PoseFilter.SIXD:
        raise ValueError("Use flip and 6drepnet-v1 for this benchmark")
    device = checked_device(args.device)
    checkpoint, network = {
        Encoder.ARCFACE: (ARCFACE, IResNet100),
        Encoder.LVFACE_B: (LVFACE_B, LVFaceB),
    }[ENCODER]
    policies = Policies.load(args.policy, device=args.device)
    comparison = None
    if args.comparison_policy:
        comparison = Policies.load(args.comparison_policy, device=args.device)
        comparison.require(Mode.IDENTIFY, [1] * 7)
    rule = policies.require(Mode.IDENTIFY, [1] * 7)
    vision = Capture(
        DETECTOR.load(args.models, RetinaFace(), device),
        checkpoint.load(args.models, network(), device),
        device,
        b"",
        protocol=PROTOCOL,
        model=ENCODER,
        pose=HEAD_POSE.load(args.models, SixDRepNet(), device),
    )
    report = {
        "pipeline_id": PIPELINE_ID,
        "gates_sha256": GATES_SHA256,
        "pose": POSE_FILTER.value,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "Apple MPS",
        "device": str(device),
        "cuda": torch.version.cuda,
        "model_sha256": [x.sha256 for x in (DETECTOR, HEAD_POSE, checkpoint)],
        "lfw_sha256": ARCHIVE_SHA256,
        "rule": {"tau": rule.tau, "delta": rule.delta, "rho": rule.rho},
        "lfw": identify(vision, args.lfw, policies, args.timing, comparison),
    }
    if args.survface:
        report["survface_sha256"] = SURVFACE
        report["survface"] = tiny_inputs(vision, args.survface)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
