"""Benchmark the pretrained GPU vision pipeline on authorized synthetic JPEGs."""

import argparse
import json
import math
import subprocess
import time
from collections import Counter
from itertools import cycle, islice
from pathlib import Path

import torch
import torchvision

from .artifacts import load_vision
from .domain import PIPELINE_ID, POSE_FILTER, Code, Face, Protocol, Upload
from .settings import Settings
from .vision import Vision


def _timings(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    values = sorted(values)
    return {
        "n": len(values),
        **{
            f"p{percentile}": round(values[math.ceil(len(values) * percentile / 100) - 1], 3)
            for percentile in (50, 95, 99)
        },
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    else:
        torch.mps.synchronize()


class VisionTiming:
    def __init__(self, vision: Vision) -> None:
        self.vision = vision
        self.decode_ms: list[float] = []
        self.active_events: dict[str, torch.cuda.Event] = {}
        self.stage_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.encoder_batches: Counter[int] = Counter()
        self._original_decode = vision._decode

    def _timed_decode(self, *args):
        started = time.perf_counter()
        result = self._original_decode(*args)
        self.decode_ms.append((time.perf_counter() - started) * 1000)
        return result

    def _record_start(self, name):
        def start(module, inputs):
            if self.vision.device.type == "cuda":
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                self.active_events[name] = event
            if name == "encoder":
                self.encoder_batches[int(inputs[0].shape[0])] += 1

        return start

    def _record_end(self, name):
        def finish(module, inputs, output):
            if self.vision.device.type != "cuda":
                return
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.stage_events.append((name, self.active_events.pop(name), event))

        return finish

    def __enter__(self):
        self._hooks = []
        for name in ("detector", "pose", "encoder"):
            model = getattr(self.vision, name)
            if model is None:
                continue
            self._hooks.append(model.register_forward_pre_hook(self._record_start(name)))
            self._hooks.append(model.register_forward_hook(self._record_end(name)))
        self.vision._decode = self._timed_decode
        return self

    def __exit__(self, *exc_info):
        self.vision._decode = self._original_decode
        for handle in self._hooks:
            handle.remove()

    def collect(self) -> dict[str, list[float]]:
        timings: dict[str, list[float]] = {"detector": [], "pose": [], "encoder": []}
        for name, start, end in self.stage_events:
            timings[name].append(start.elapsed_time(end))
        return timings


def _measure(
    vision: Vision,
    clips: list[list[Upload]],
    *,
    webcam: bool,
    attempts: int,
) -> dict[str, object]:
    device = next(vision.encoder.parameters()).device
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    latency_ms = []
    decode_ms = []
    frame_outcomes: Counter[str] = Counter()
    accepted_frames: Counter[int] = Counter()

    with VisionTiming(vision) as timing:
        started_run = time.perf_counter()
        for clip in islice(cycle(clips), attempts):
            _sync(device)
            first_decode = len(timing.decode_ms)
            started = time.perf_counter()
            result = vision.process(clip, webcam=webcam)
            _sync(device)
            latency_ms.append((time.perf_counter() - started) * 1000)
            decode_ms.append(sum(timing.decode_ms[first_decode:]))
            accepted_frames[sum(isinstance(item, Face) for item in result)] += 1
            for item in result:
                if isinstance(item, Face):
                    if item.embedding.device != device:
                        raise RuntimeError("embedding left the expected GPU device")
                    frame_outcomes["accepted"] += 1
                else:
                    frame_outcomes[item.value] += 1
        wall_seconds = time.perf_counter() - started_run
        stage_ms = timing.collect()

    return {
        "attempts": attempts,
        "wall_ms": _timings(latency_ms),
        "decode_cpu_ms": _timings(decode_ms),
        "detector_cuda_ms": _timings(stage_ms["detector"]),
        "pose_cuda_ms": _timings(stage_ms["pose"]),
        "encoder_cuda_ms": _timings(stage_ms["encoder"]),
        "encoder_batch_histogram": dict(timing.encoder_batches),
        "accepted_frames_per_attempt": dict(accepted_frames),
        "frame_outcomes": dict(frame_outcomes),
        "attempts_per_second": round(attempts / wall_seconds, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1)
        if device.type == "cuda"
        else None,
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 1024**2, 1)
        if device.type == "cuda"
        else None,
    }


def _bench(
    vision: Vision,
    clips: list[list[Upload]],
    *,
    webcam: bool,
    attempts: int,
    warmup: int,
    repetitions: int,
) -> dict[str, object]:
    for clip in islice(cycle(clips), warmup):
        vision.process(clip, webcam=webcam)
    _sync(vision.device)
    runs = [_measure(vision, clips, webcam=webcam, attempts=attempts) for _ in range(repetitions)]
    return {"warmup": warmup, "distinct_clips": len(clips), "runs": runs}


def _cosine_sanity(vision: Vision, rows: list[list[Upload]]) -> dict[str, object]:
    templates = [vision.process([row[0]], webcam=False)[0] for row in rows]
    queries = [vision.process(row[1:], webcam=True) for row in rows]
    if any(not isinstance(template, Face) for template in templates):
        return {"status": "registration_fixture_rejected"}
    enrolled = torch.stack([template.embedding for template in templates])
    genuine = []
    impostors = []
    top1 = 0
    for index, query in enumerate(queries):
        valid = [face.embedding for face in query if isinstance(face, Face)]
        if len(valid) < 2:
            continue
        scores = (torch.stack(valid) @ enrolled.T).amin(dim=0)
        top1 += int(scores.argmax().item() == index)
        for target, score in enumerate(scores.tolist()):
            (genuine if target == index else impostors).append(score)
    return {
        "synthetic_queries_scored": len(genuine),
        "top1_same_row": top1,
        "min_genuine_score": round(min(genuine), 6) if genuine else None,
        "max_impostor_score": round(max(impostors), 6) if impostors else None,
    }


@torch.inference_mode()
def _ijb_sanity(vision: Vision, rows: list[list[Upload]]) -> dict[str, object]:
    """Compare one still template to one video template per synthetic identity."""
    scores = []
    for row in rows:
        samples = []
        for upload in row:
            decoded = vision._decode(upload, webcam=False, index=0)
            _, scales, offsets, boxes, confidences, points = vision._detect([decoded])
            i = vision._face_index(boxes[0], confidences[0])
            if isinstance(i, Code):
                return {"status": i.value}
            landmarks = (points[0, i] - offsets[0]) / scales[0]
            crop = vision._reference_crop(decoded, landmarks)
            if crop is None:
                return {"status": Code.INVALID_LANDMARKS.value}
            samples.append((crop, confidences[0, i]))
        still = vision.ijb_template([samples[:1]])
        video = vision.ijb_template([samples[1:]])
        scores.append(round((still @ video).item(), 6))
    return {"same_row_video_cosines": scores}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixtures",
        type=Path,
        required=True,
        help="Sorted photo-*.jpg files in rows of four: one reference and three query frames",
    )
    parser.add_argument(
        "--models", type=Path, required=True, help="Directory with manifest and checkpoints"
    )
    parser.add_argument("--device", required=True, choices=("cuda:0", "mps"))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--registration-attempts", type=int, default=60)
    parser.add_argument("--webcam-attempts", type=int, default=200)
    args = parser.parse_args()
    if (
        min(args.registration_attempts, args.webcam_attempts, args.repetitions) < 1
        or args.warmup < 0
    ):
        parser.error("attempts and repetitions must be positive and warmup must be nonnegative")
    files = [
        Upload(path.read_bytes(), "image/jpeg")
        for path in sorted(args.fixtures.glob("photo-*.jpg"))
    ]
    if len(files) < 8 or len(files) % 4:
        parser.error("--fixtures must contain at least two sorted rows of four photo-*.jpg files")
    rows = [files[index : index + 4] for index in range(0, len(files), 4)]
    started = time.perf_counter()
    vision = load_vision(Settings("", "", bytes(32), args.models, None, args.device, ()))
    _sync(vision.device)
    load_seconds = time.perf_counter() - started
    common = {"warmup": args.warmup, "repetitions": args.repetitions}
    registration = _bench(
        vision,
        [[row[0]] for row in rows],
        webcam=False,
        attempts=args.registration_attempts,
        **common,
    )
    webcam = _bench(
        vision,
        [row[1:] for row in rows],
        webcam=True,
        attempts=args.webcam_attempts,
        **common,
    )
    report = {
        "pipeline": PIPELINE_ID,
        "pose_filter": POSE_FILTER.value,
        "fixture_count": len(files),
        "device": torch.cuda.get_device_name(vision.device)
        if args.device == "cuda:0"
        else subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "runtime": args.device,
        "vram_mib": round(torch.cuda.get_device_properties(vision.device).total_memory / 1024**2, 1)
        if args.device == "cuda:0"
        else None,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "checkpoint_load_and_startup_warmup_seconds": round(load_seconds, 3),
        "registration": registration,
        "webcam": webcam,
        "synthetic_cosine_sanity": _cosine_sanity(vision, rows),
    }
    if vision.protocol is Protocol.FLIP:
        report["synthetic_ijb_pooling"] = _ijb_sanity(vision, rows)
    print(json.dumps(report, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
