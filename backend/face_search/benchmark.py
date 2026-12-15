"""Measure the local webcam API with authorized, three-frame fixtures."""

import argparse
import json
import math
import os
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import cycle, islice
from pathlib import Path
from time import perf_counter
from uuid import UUID

import httpx

from .domain import Mode

_MAX_FRAME_BYTES = 1024 * 1024

_DECISION_STATUSES = {
    Mode.SEARCH: frozenset({"results"}),
    Mode.IDENTIFY: frozenset({"match", "unknown"}),
    Mode.VERIFY: frozenset({"face_match", "no_match"}),
}


@dataclass(frozen=True)
class Fixture:
    frames: tuple[bytes, ...]
    person_id: UUID | None

    @classmethod
    def read_manifest(cls, path: Path, *, require_person_id: bool) -> list["Fixture"]:
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("could not read the fixture manifest as JSON") from exc

        if not isinstance(rows, list) or not rows:
            raise ValueError("the fixture manifest must be a nonempty JSON array")

        root = path.resolve().parent
        fixtures = []
        for index, row in enumerate(rows, start=1):
            try:
                fixtures.append(cls._from_row(row, root, require_person_id))
            except (OSError, ValueError) as exc:
                raise ValueError(
                    f"fixture {index} must contain three valid JPEG paths"
                    " and a UUID person_id when running Verify"
                ) from exc
        return fixtures

    @classmethod
    def _from_row(cls, row: object, root: Path, require_person_id: bool) -> "Fixture":
        if not isinstance(row, dict) or set(row) - {"frames", "person_id"}:
            raise ValueError("invalid fixture fields")

        paths = row.get("frames")
        if not isinstance(paths, list) or len(paths) != 3:
            raise ValueError("expected exactly three frames")
        frames = tuple(cls._read_frame(root, path) for path in paths)

        value = row.get("person_id")
        if value is None and not require_person_id:
            return cls(frames, None)
        if not isinstance(value, str):
            raise ValueError("a UUID person_id is required")
        return cls(frames, UUID(value))

    @staticmethod
    def _read_frame(root: Path, value: object) -> bytes:
        if not isinstance(value, str) or Path(value).is_absolute():
            raise ValueError("frame paths must be relative to the manifest")
        path = (root / value).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("frame paths must point to files below the manifest directory")
        with path.open("rb") as frame:
            content = frame.read(_MAX_FRAME_BYTES + 1)
        if len(content) > _MAX_FRAME_BYTES or not content.startswith(b"\xff\xd8\xff"):
            raise ValueError("frames must be JPEG files no larger than 1 MiB")
        return content


@dataclass(frozen=True)
class Sample:
    seconds: float
    status: str


def _request(client: httpx.Client, mode: Mode, fixture: Fixture) -> Sample:
    data = {"consent_confirmed": "true"}
    if mode is Mode.VERIFY:
        data["person_id"] = str(fixture.person_id)
    files = [
        ("frames", (f"frame-{index}.jpg", content, "image/jpeg"))
        for index, content in enumerate(fixture.frames, start=1)
    ]

    start = perf_counter()
    try:
        response = client.post(f"/api/v1/{mode}", data=data, files=files)
    except httpx.TimeoutException:
        return Sample(perf_counter() - start, "timeout")
    except httpx.RequestError:
        return Sample(perf_counter() - start, "transport_error")

    elapsed = perf_counter() - start
    if response.status_code != 200:
        return Sample(elapsed, f"http_{response.status_code}")
    try:
        payload = response.json()
    except ValueError:
        return Sample(elapsed, "unexpected_response")
    status = payload.get("status") if isinstance(payload, dict) else None
    valid_statuses = _DECISION_STATUSES[mode] | {"retry"}
    if mode is not Mode.VERIFY:
        valid_statuses |= {"empty"}
    if not isinstance(status, str) or status not in valid_statuses:
        return Sample(elapsed, "unexpected_response")
    return Sample(elapsed, status)


def _percentiles(samples: Sequence[Sample]) -> dict[str, float] | None:
    if not samples:
        return None
    durations = sorted(sample.seconds * 1000 for sample in samples)
    return {
        f"p{percent}": round(durations[math.ceil(percent * len(durations) / 100) - 1], 3)
        for percent in (50, 95, 99)
    }


def _benchmark(
    client: httpx.Client,
    mode: Mode,
    fixtures: Sequence[Fixture],
    *,
    count: int,
    warmup: int,
    concurrency: int,
) -> tuple[dict[str, object], bool]:
    for fixture in islice(cycle(fixtures), warmup):
        _request(client, mode, fixture)

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        start = perf_counter()
        samples = list(
            executor.map(
                lambda fixture: _request(client, mode, fixture), islice(cycle(fixtures), count)
            )
        )
        elapsed = perf_counter() - start

    decisions = [sample for sample in samples if sample.status in _DECISION_STATUSES[mode]]
    return {
        "mode": mode.value,
        "requests": count,
        "wall_seconds": round(elapsed, 3),
        "requests_per_second": round(count / elapsed, 3),
        "outcomes": dict(sorted(Counter(sample.status for sample in samples).items())),
        "request_ms": _percentiles(samples),
        "decision_request_ms": _percentiles(decisions),
    }, bool(decisions)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--mode", choices=["all", *Mode], default=Mode.SEARCH)
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--requests", type=int, default=60, help="Timed requests per mode")
    parser.add_argument("--warmup", type=int, default=5, help="Untimed serial requests per mode")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--timeout", type=float, default=15.0, help="HTTP operation timeout in seconds"
    )
    parser.add_argument("--confirm-consent", action="store_true", required=True)
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.requests < 1 or args.warmup < 0 or args.concurrency < 1:
        parser.error("requests and concurrency must be positive, and warmup must be nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    token = os.environ.get("FACE_TOKEN")
    if not token:
        parser.error("set FACE_TOKEN in the benchmark process environment")

    modes = list(Mode) if args.mode == "all" else [Mode(args.mode)]
    try:
        fixtures = Fixture.read_manifest(args.fixtures, require_person_id=Mode.VERIFY in modes)
    except ValueError as exc:
        parser.error(str(exc))

    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}",
        headers={"Authorization": f"Bearer {token}"},
        timeout=args.timeout,
        follow_redirects=False,
        trust_env=False,
        limits=httpx.Limits(
            max_connections=args.concurrency, max_keepalive_connections=args.concurrency
        ),
    ) as client:
        try:
            ready = client.get("/health/ready")
        except httpx.RequestError:
            parser.exit(1, "Could not reach the local backend readiness endpoint.\n")
        if ready.status_code != 200:
            parser.exit(1, f"Local backend is not ready (HTTP {ready.status_code}).\n")

        results = [
            _benchmark(
                client,
                mode,
                fixtures,
                count=args.requests,
                warmup=args.warmup,
                concurrency=args.concurrency,
            )
            for mode in modes
        ]

    print(
        json.dumps(
            {
                "fixture_count": len(fixtures),
                "concurrency": args.concurrency,
                "warmup_requests_per_mode": args.warmup,
                "modes": [report for report, _ in results],
            },
            indent=2,
        )
    )
    return 0 if all(has_decisions for _, has_decisions in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
