"""Decision policies and offline threshold selection from authorized exact scores."""

import argparse
import json
import logging
import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal
from uuid import UUID

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    ValidationError,
    model_validator,
)

from .domain import (
    GATES_SHA256,
    MAX_PEOPLE,
    MAX_PHOTOS,
    PIPELINE_ID,
    POSE_FILTER,
    Code,
    Mode,
    PoseFilter,
    Problem,
)

FRAME_COUNT = 3
# Pinned to the pre-configuration capture rules, independent of edits to pipeline.json.
LEGACY_GATES_SHA256 = "4064e9e8cbb99ee82aaecd24959545fff71bea17fb405dbe3025ab15235bd81a"

logger = logging.getLogger(__name__)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Cosine = Annotated[FiniteFloat, Field(ge=-1, le=1)]
Margin = Annotated[FiniteFloat, Field(ge=0, le=2)]


class PolicyKind(StrEnum):
    EXPERIMENTAL = "experimental"
    CALIBRATED = "calibrated"


class _ArtifactModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class CountRange(_ArtifactModel):
    min: Annotated[int, Field(ge=1)]
    max: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def ordered(self) -> "CountRange":
        if self.min > self.max:
            raise ValueError("range endpoints must be ordered")
        return self

    def contains(self, count: int) -> bool:
        return self.min <= count <= self.max


class Policy(_ArtifactModel):
    policy_id: Text
    kind: PolicyKind = Field(strict=False)
    reference_source: Literal["manual_enrollment"]
    aggregation: Literal["min_over_frames_max_over_photos"]
    frame_count: Literal[3]
    precision: Literal["float32"]
    runtime: Literal["mps", "cuda:0"]
    gallery_people: CountRange
    photos_per_person: CountRange
    rho: Cosine
    tau: Cosine
    delta: Margin | None = None
    tau_single: Cosine | None = None
    evaluation: Text

    @model_validator(mode="after")
    def storage_limits(self) -> "Policy":
        if self.gallery_people.max > MAX_PEOPLE or self.photos_per_person.max > MAX_PHOTOS:
            raise ValueError("policy exceeds storage limits")
        return self

    def covers(self, mode: Mode, people_count: int) -> bool:
        if not 1 <= people_count <= MAX_PEOPLE:
            return False
        count = 1 if mode is Mode.VERIFY else people_count
        if not self.gallery_people.contains(count):
            return False
        if mode is Mode.IDENTIFY:
            return self.tau_single is not None if count == 1 else self.delta is not None
        return True


class Policies:
    def __init__(self, policies: dict[Mode, Policy] | None = None) -> None:
        self._policies = dict(policies or {})

    @classmethod
    def load(cls, path: Path | None, *, device: str | None = None) -> "Policies":
        if path is None:
            return cls()
        try:
            document = json.loads(path.read_bytes())
        except (OSError, ValueError):
            logger.warning("Could not read the local matching policy file")
            return cls()
        if (
            not isinstance(document, dict)
            or document.get("pipeline_id") != PIPELINE_ID
            or document.get("pose_filter", PoseFilter.OFF) != POSE_FILTER
            or document.get("gates_sha256", LEGACY_GATES_SHA256) != GATES_SHA256
            or not isinstance(document.get("modes"), dict)
        ):
            logger.warning("The local matching policy file has an incompatible pipeline or shape")
            return cls()

        policies = {}
        for mode in Mode:
            payload = document["modes"].get(mode.value)
            if payload is None:
                continue
            try:
                policy = Policy.model_validate(payload)
                cls._check_mode(mode, policy)
                if device is not None and policy.runtime != device:
                    raise ValueError("Policy was evaluated on a different runtime")
            except (ValidationError, ValueError):
                logger.warning("Ignoring an invalid %s policy", mode.value)
                continue
            policies[mode] = policy
            if policy.kind is PolicyKind.EXPERIMENTAL:
                logger.warning("The %s policy is an experimental setting for supervised use", mode)
        return cls(policies)

    def status(self, mode: Mode, people_count: int) -> dict[str, str | None]:
        if people_count == 0:
            return {"state": "empty", "policy_id": None}
        policy = self._policies.get(mode)
        if policy is None or not policy.covers(mode, people_count):
            return {"state": "uncalibrated", "policy_id": None}
        return {"state": "ready", "policy_id": policy.policy_id, "policy_kind": policy.kind.value}

    def enabled(self, mode: Mode) -> bool:
        return mode in self._policies

    def configured(self, mode: Mode) -> Policy:
        policy = self._policies.get(mode)
        if policy is None:
            raise Problem(Code.NOT_CALIBRATED)
        return policy

    def require(self, mode: Mode, photo_counts: list[int]) -> Policy:
        policy = self.configured(mode)
        if (
            not photo_counts
            or not policy.covers(mode, len(photo_counts))
            or not all(policy.photos_per_person.contains(count) for count in photo_counts)
        ):
            raise Problem(Code.NOT_CALIBRATED)
        return policy

    @staticmethod
    def _check_mode(mode: Mode, policy: Policy) -> None:
        if mode is Mode.VERIFY and policy.gallery_people != CountRange(min=1, max=1):
            raise ValueError("Verify is calibrated for one claimed person")
        if mode is Mode.IDENTIFY:
            if not all(
                policy.covers(mode, size)
                for size in (policy.gallery_people.min, policy.gallery_people.max)
            ):
                raise ValueError("Identify must cover both endpoints of the declared gallery range")
        elif policy.delta is not None or policy.tau_single is not None:
            raise ValueError("Only Identify accepts a margin and a single-person cutoff")


class _Cohorts(_ArtifactModel):
    development: list[UUID]
    calibration: list[UUID]
    held_out: list[UUID]

    @model_validator(mode="after")
    def disjoint(self) -> "_Cohorts":
        identities = self.development + self.calibration + self.held_out
        if not all((self.development, self.calibration, self.held_out)) or len(
            set(identities)
        ) != len(identities):
            raise ValueError("development, calibration and held-out cohorts must be disjoint")
        return self


class _Attempt(_ArtifactModel):
    gallery: Text
    identity: UUID
    scores: list[dict[UUID, Cosine]] = Field(max_length=FRAME_COUNT)
    pair_cosines: list[Cosine] = Field(max_length=FRAME_COUNT)
    multiple_faces: bool = False


class _Dataset(_ArtifactModel):
    pipeline_id: Text
    pose_filter: PoseFilter = Field(default=PoseFilter.OFF, strict=False)
    gates_sha256: str = LEGACY_GATES_SHA256
    reference_source: Literal["manual_enrollment"]
    runtime: Literal["mps", "cuda:0"]
    evaluation: Text
    cohorts: _Cohorts
    galleries: dict[Text, dict[UUID, Annotated[int, Field(ge=1, le=MAX_PHOTOS)]]]
    attempts: list[_Attempt] = Field(min_length=1)

    def trials(self, mode: Mode) -> list["_Trial"]:
        if (
            self.pipeline_id != PIPELINE_ID
            or self.pose_filter != POSE_FILTER
            or self.gates_sha256 != GATES_SHA256
        ):
            raise ValueError("calibration scores use a different pipeline")
        allowed = set(self.cohorts.calibration)
        for gallery in self.galleries.values():
            if not 1 <= len(gallery) <= MAX_PEOPLE or not gallery.keys() <= allowed:
                raise ValueError("every gallery must contain only calibration-cohort identities")
            if mode is Mode.VERIFY and len(gallery) != 1:
                raise ValueError(
                    "Verify calibration galleries must contain just the claimed person"
                )
        trials = []
        for attempt in self.attempts:
            if attempt.identity not in allowed or attempt.gallery not in self.galleries:
                raise ValueError("every attempt must use a calibration identity and gallery")
            gallery = self.galleries[attempt.gallery]
            usable_frames = len(attempt.scores)
            if len(attempt.pair_cosines) != usable_frames * (usable_frames - 1) // 2:
                raise ValueError("pair_cosines must contain all pairs of usable frames")
            if any(row.keys() != gallery.keys() for row in attempt.scores):
                raise ValueError("each usable frame must contain an exact score for every person")
            trials.append(_Trial.from_attempt(mode, gallery, attempt))
        return trials


@dataclass(frozen=True)
class _Trial:
    gallery_size: int
    photo_counts: tuple[int, ...]
    genuine: bool
    pair_floor: float
    capture_retry: bool
    score: float
    margin: float
    target_rank: int
    correct_leader: bool

    @classmethod
    def from_attempt(cls, mode: Mode, gallery: dict[UUID, int], attempt: _Attempt) -> "_Trial":
        genuine = attempt.identity in gallery
        retry = attempt.multiple_faces or len(attempt.scores) < 2
        pair_floor = min(attempt.pair_cosines, default=-1.0)
        score, margin, target_rank, correct_leader = -1.0, -1.0, 0, False
        if not retry:
            rows = [
                sorted(row, key=lambda person: (-np.float32(row[person]), person))
                for row in attempt.scores
            ]
            if mode is Mode.IDENTIFY:
                leader = rows[0][0]
                retry = any(row[0] != leader for row in rows)
                score = min(
                    row[positions[0]] for row, positions in zip(attempt.scores, rows, strict=True)
                )
                correct_leader = leader == attempt.identity
                if len(gallery) > 1:
                    margin = min(
                        float(np.float32(row[positions[0]]) - np.float32(row[positions[1]]))
                        for row, positions in zip(attempt.scores, rows, strict=True)
                    )
            else:
                robust = {
                    person: min(np.float32(row[person]) for row in attempt.scores)
                    for person in gallery
                }
                ranking = sorted(robust, key=lambda person: (-robust[person], person))
                if mode is Mode.SEARCH and genuine:
                    target_rank = ranking.index(attempt.identity) + 1
                    score = robust[attempt.identity]
                else:
                    score = robust[ranking[0]]
        return cls(
            len(gallery),
            tuple(gallery.values()),
            genuine,
            float(np.float32(pair_floor)),
            retry,
            float(np.float32(score)),
            margin,
            target_rank,
            correct_leader,
        )


@dataclass(frozen=True)
class _Selection:
    tau: float
    delta: float
    correct: int
    false: int
    wrong: int

    def preference(self) -> tuple[int, int, int, float, float]:
        return self.correct, -self.false, -self.wrong, self.tau, self.delta


class _Sweep:
    def __init__(self, mode: Mode, trials: list[_Trial], max_false_rate: float, grid: int):
        self.mode = mode
        self.genuine = np.array([trial.genuine for trial in trials], dtype=bool)
        self.pair_floor = np.array([trial.pair_floor for trial in trials], dtype=np.float32)
        self.hard_retry = np.array([trial.capture_retry for trial in trials], dtype=bool)
        self.scores = np.array([trial.score for trial in trials], dtype=np.float32)
        self.margins = np.array([trial.margin for trial in trials], dtype=np.float32)
        self.can_succeed = np.array(
            [
                {
                    Mode.SEARCH: 1 <= trial.target_rank <= 3,
                    Mode.IDENTIFY: trial.correct_leader,
                    Mode.VERIFY: trial.genuine,
                }[mode]
                for trial in trials
            ],
            dtype=bool,
        )
        self.max_false_rate = max_false_rate
        self.use_margin = mode is Mode.IDENTIFY and trials[0].gallery_size > 1
        self.taus = list(_cutoffs(self.scores[~self.hard_retry], -1, 1, grid))
        if self.use_margin:
            self.deltas = list(_cutoffs(self.margins[self.margins > 0], 0, 2, grid))
        else:
            self.deltas = [0.0]

    def select(self, rho: float) -> tuple[_Selection, int] | None:
        usable = ~self.hard_retry & (self.pair_floor >= np.float32(rho))
        negatives = ~self.genuine
        if self.mode is Mode.VERIFY:
            negatives &= usable
        if not (~self.genuine & usable).any() or not (self.genuine & usable).any():
            return None

        best = None
        for delta in self.deltas:
            eligible = usable.copy()
            if self.use_margin:
                eligible &= (self.margins > 0) & (self.margins >= delta)
            correct = self._counts(eligible & self.genuine & self.can_succeed)
            false = self._counts(eligible & negatives)
            wrong = self._counts(eligible & self.genuine & ~self.can_succeed)
            for index in np.flatnonzero(false <= self.max_false_rate * negatives.sum()):
                selection = _Selection(
                    self.taus[index],
                    delta,
                    int(correct[index]),
                    int(false[index]),
                    int(wrong[index]) if self.mode is Mode.IDENTIFY else 0,
                )
                if best is None or selection.preference() > best.preference():
                    best = selection
        if best is None:
            return None
        return best, int((~usable).sum())

    def _counts(self, mask: np.ndarray) -> np.ndarray:
        scores = np.sort(self.scores[mask])
        return scores.size - scores.searchsorted(self.taus, side="left")


def _cutoffs(values: np.ndarray, floor: float, ceiling: float, grid: int) -> list[float]:
    values = np.unique(values)
    if len(values) > grid:
        values = values[np.linspace(0, len(values) - 1, grid, dtype=int)]
    observed = np.concatenate((values, np.nextafter(values, np.float32(np.inf))))
    return [
        float(number)
        for number in np.unique([floor, *observed, ceiling])
        if floor <= number <= ceiling
    ]


def _choose(
    mode: Mode,
    trials: list[_Trial],
    max_false_rate: float,
    max_retry_rate: float,
    grid: int,
) -> tuple[dict[str, float], dict[str, int]]:
    buckets = {"all": trials}
    if mode is Mode.IDENTIFY:
        buckets = {
            "single": [trial for trial in trials if trial.gallery_size == 1],
            "multiple": [trial for trial in trials if trial.gallery_size > 1],
        }
    sweeps = {
        name: _Sweep(mode, subset, max_false_rate, grid)
        for name, subset in buckets.items()
        if subset
    }
    best = None
    thresholds = {}
    summary = {}
    pair_floors = np.array([trial.pair_floor for trial in trials], np.float32)
    for rho in _cutoffs(pair_floors, -1, 1, grid):
        choices = {name: sweep.select(rho) for name, sweep in sweeps.items()}
        if any(choice is None for choice in choices.values()):
            continue
        selected = {name: choice[0] for name, choice in choices.items() if choice is not None}
        retries = sum(choice[1] for choice in choices.values() if choice is not None)
        if retries > max_retry_rate * len(trials):
            continue
        correct = sum(choice.correct for choice in selected.values())
        false = sum(choice.false for choice in selected.values())
        wrong = sum(choice.wrong for choice in selected.values())
        preference = (correct, -false, -wrong, -retries, -rho)
        if best is not None and preference <= best:
            continue
        best = preference
        thresholds = {"rho": rho}
        if mode is Mode.IDENTIFY:
            if (single := selected.get("single")) is not None:
                thresholds["tau_single"] = single.tau
            if (multiple := selected.get("multiple")) is not None:
                thresholds.update(tau=multiple.tau, delta=multiple.delta)
            else:
                thresholds["tau"] = thresholds["tau_single"]
        else:
            thresholds["tau"] = selected["all"].tau
        genuine_attempts = sum(trial.genuine for trial in trials)
        genuine_retries = sum(
            trial.genuine and (trial.capture_retry or trial.pair_floor < rho) for trial in trials
        )
        summary = {
            "attempts": len(trials),
            "genuine_attempts": genuine_attempts,
            "impostor_attempts": len(trials) - genuine_attempts,
            "genuine_completed": genuine_attempts - genuine_retries,
            "impostor_completed": len(trials) - genuine_attempts - retries + genuine_retries,
            "correct": correct,
            "false": false,
            "wrong_name": wrong,
            "retries": retries,
        }
    if best is None:
        raise ValueError("no operating point met the supplied false-positive and retry budgets")
    return thresholds, summary


def _policy(
    *,
    policy_id: str,
    kind: PolicyKind,
    runtime: str,
    evaluation: str,
    gallery: tuple[int, int],
    photos: tuple[int, int],
    **thresholds: float,
) -> Policy:
    return Policy(
        policy_id=policy_id,
        kind=kind,
        reference_source="manual_enrollment",
        aggregation="min_over_frames_max_over_photos",
        frame_count=FRAME_COUNT,
        precision="float32",
        runtime=runtime,
        evaluation=evaluation,
        gallery_people=CountRange(min=gallery[0], max=gallery[1]),
        photos_per_person=CountRange(min=photos[0], max=photos[1]),
        **thresholds,
    )


def _provenance() -> dict[str, str]:
    return {
        "pipeline_id": PIPELINE_ID,
        "pose_filter": POSE_FILTER.value,
        "gates_sha256": GATES_SHA256,
    }


def _write_policies(path: Path, modes: dict[Mode, Policy]) -> None:
    for mode, policy in modes.items():
        Policies._check_mode(mode, policy)
    document = {
        **_provenance(),
        "modes": {
            mode.value: policy.model_dump(mode="json", exclude_none=True)
            for mode, policy in modes.items()
        },
    }
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".face-policy-"
    ) as stream:
        stream.write(json.dumps(document, indent=2) + "\n")
        stream.flush()
        os.link(stream.name, path)


def _experimental(args: argparse.Namespace) -> None:
    ranges = {
        "gallery": (args.gallery_min, args.gallery_max),
        "photos": (args.photos_min, args.photos_max),
    }
    common = {
        "kind": PolicyKind.EXPERIMENTAL,
        "runtime": args.runtime,
        "evaluation": "Unmeasured settings for a supervised pilot only",
        "rho": args.rho,
    }
    modes = {
        Mode.SEARCH: _policy(
            policy_id=f"{args.policy_id}-search", tau=args.search_tau, **common, **ranges
        ),
        Mode.IDENTIFY: _policy(
            policy_id=f"{args.policy_id}-identify",
            tau=args.identify_tau,
            tau_single=args.identify_single_tau,
            delta=args.identify_delta,
            **common,
            **ranges,
        ),
        Mode.VERIFY: _policy(
            policy_id=f"{args.policy_id}-verify",
            tau=args.verify_tau,
            gallery=(1, 1),
            photos=ranges["photos"],
            **common,
        ),
    }
    _write_policies(args.output, modes)


def _calibrate(args: argparse.Namespace) -> None:
    if not 0 <= args.max_false_rate <= 1 or not 0 <= args.max_retry_rate <= 1:
        raise ValueError("rates must be between zero and one")
    if args.grid < 2:
        raise ValueError("grid must be at least 2")
    dataset = _Dataset.model_validate_json(args.input.read_bytes())
    trials = dataset.trials(args.mode)
    thresholds, summary = _choose(
        args.mode, trials, args.max_false_rate, args.max_retry_rate, args.grid
    )
    sizes = [trial.gallery_size for trial in trials]
    counts = [count for trial in trials for count in trial.photo_counts]
    policy = _policy(
        policy_id=args.policy_id,
        kind=PolicyKind.CALIBRATED,
        runtime=dataset.runtime,
        evaluation=dataset.evaluation,
        gallery=(min(sizes), max(sizes)),
        photos=(min(counts), max(counts)),
        **thresholds,
    )
    _write_policies(args.output, {args.mode: policy})
    print(json.dumps(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    provenance = commands.add_parser("provenance", help="print metadata for a new score file")
    provenance.set_defaults(run=lambda args: print(json.dumps(_provenance(), indent=2)))
    experimental = commands.add_parser(
        "experimental", help="write explicit supervised pilot settings"
    )
    experimental.add_argument("--runtime", required=True, choices=("mps", "cuda:0"))
    experimental.add_argument("--gallery-min", type=int, default=1)
    experimental.add_argument("--gallery-max", type=int, default=MAX_PEOPLE)
    experimental.add_argument("--photos-min", type=int, default=1)
    experimental.add_argument("--photos-max", type=int, default=MAX_PHOTOS)
    for flag in (
        "rho",
        "search-tau",
        "identify-tau",
        "identify-single-tau",
        "identify-delta",
        "verify-tau",
    ):
        experimental.add_argument(f"--{flag}", type=float, required=True)
    experimental.set_defaults(run=_experimental)

    calibrate = commands.add_parser(
        "calibrate", help="select thresholds on authorized calibration data"
    )
    calibrate.add_argument("--input", required=True, type=Path)
    calibrate.add_argument("--mode", required=True, type=Mode, choices=list(Mode))
    calibrate.add_argument("--max-false-rate", required=True, type=float)
    calibrate.add_argument("--max-retry-rate", required=True, type=float)
    calibrate.add_argument("--grid", type=int, default=21)
    calibrate.set_defaults(run=_calibrate)

    for command in (experimental, calibrate):
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--policy-id", required=True)
    args = parser.parse_args()
    try:
        args.run(args)
    except ValidationError as exc:
        for issue in exc.errors(include_input=False, include_context=False, include_url=False):
            print(f"{'.'.join(map(str, issue['loc']))}: {issue['msg']}")
        parser.exit(status=2)
    except (OSError, ValueError) as exc:
        parser.exit(status=2, message=f"{exc}\n")


if __name__ == "__main__":
    main()
