"""Exact face search and decision rules on the selected GPU."""

from dataclasses import dataclass
from threading import Lock
from uuid import UUID

import numpy as np
import torch

from .calibration import FRAME_COUNT, Policies, Policy
from .domain import DIMENSIONS, MAX_PEOPLE, MAX_PHOTOS, Code, Face, Mode, Problem, Snapshot

_UNIT_NORM_TOLERANCE = 1e-3


@dataclass(frozen=True, slots=True)
class _Person:
    id: UUID
    name: str
    photos: tuple[UUID, ...]

    def candidate(self, photo: int, score: float) -> dict:
        return {
            "person_id": str(self.id),
            "display_name": self.name,
            "photo_id": str(self.photos[photo]),
            "score": score,
        }


@dataclass(frozen=True, slots=True)
class _Matrix:
    snapshot: Snapshot
    people: tuple[_Person, ...]
    embeddings: torch.Tensor
    valid: torch.Tensor


class Matcher:
    def __init__(self, device: torch.device, policies: Policies):
        if device.type not in {"mps", "cuda"}:
            raise ValueError("Matching requires an MPS or CUDA device")
        self.device = device
        self.policies = policies
        self._cache: _Matrix | None = None
        self._lock = Lock()
        self._cache_generation = 0

    @property
    def cached(self) -> Snapshot | None:
        with self._lock:
            return self._cache.snapshot if self._cache is not None else None

    def invalidate(self) -> None:
        with self._lock:
            self._cache_generation += 1
            self._cache = None

    @torch.inference_mode()
    def decide(self, mode: Mode, faces: list[Face | Code], snapshot: Snapshot) -> dict:
        if len(faces) != FRAME_COUNT:
            raise Problem(Code.INVALID_INPUT)
        if snapshot.templates is not None and not snapshot.templates:
            if mode is Mode.VERIFY:
                raise Problem(Code.NOT_FOUND)
            self.invalidate()
            return {"status": "empty"}
        try:
            gallery = self._gallery(mode, snapshot)
            policy = self.policies.require(mode, [len(person.photos) for person in gallery.people])
            if Code.MULTIPLE_FACES in faces:
                return self._retry(Code.MULTIPLE_FACES)
            embeddings = [face.embedding for face in faces if isinstance(face, Face)]
            if len(embeddings) < 2:
                return self._retry(next(face for face in faces if isinstance(face, Code)))

            queries = self._queries(embeddings)
            pair_cosines = (queries @ queries.T).clamp_(-1.0, 1.0)
            diagonal = torch.eye(len(embeddings), device=self.device, dtype=torch.bool)
            if bool((pair_cosines.masked_fill(diagonal, 1.0).amin() < policy.rho).item()):
                return self._retry(Code.UNSTABLE)

            comparisons = (queries @ gallery.embeddings.flatten(0, 1).T).clamp_(-1.0, 1.0)
            photo_scores = comparisons.reshape(len(embeddings), len(gallery.people), MAX_PHOTOS)
            scores, photos = photo_scores.masked_fill(~gallery.valid, -torch.inf).max(dim=-1)

            if mode is Mode.VERIFY:
                accepted = bool((scores.amin() >= policy.tau).item())
                return {
                    "status": "face_match" if accepted else "no_match",
                    "accepted_frames": len(embeddings),
                }
            if mode is Mode.SEARCH:
                return self._search(gallery.people, scores, photos, policy)
            return self._identify(gallery.people, scores, photos, policy)
        except RuntimeError as exc:
            raise Problem(Code.MODEL_UNAVAILABLE) from exc

    def _gallery(self, mode: Mode, snapshot: Snapshot) -> _Matrix:
        if mode is Mode.VERIFY:
            matrix = self._build(snapshot)
            if len(matrix.people) != 1:
                raise Problem(Code.STORE_UNAVAILABLE)
            return matrix

        with self._lock:
            cached = self._cache
            generation = self._cache_generation
        if snapshot.templates is None:
            if (
                cached is None
                or snapshot.revision != cached.snapshot.revision
                or snapshot.expires_at != cached.snapshot.expires_at
            ):
                raise Problem(Code.GALLERY_CHANGED)
            return cached

        matrix = self._build(snapshot)
        with self._lock:
            if generation == self._cache_generation:
                self._cache = matrix
        return matrix

    def _build(self, snapshot: Snapshot) -> _Matrix:
        if not snapshot.templates:
            raise Problem(Code.STORE_UNAVAILABLE)
        templates = sorted(
            snapshot.templates, key=lambda template: (template.person_id, template.photo_id)
        )
        grouped = {}
        photo_ids = set()
        for template in templates:
            if template.photo_id in photo_ids or template.embedding.shape != (DIMENSIONS,):
                raise Problem(Code.STORE_UNAVAILABLE)
            photo_ids.add(template.photo_id)
            grouped.setdefault(template.person_id, []).append(template)
        if len(grouped) > MAX_PEOPLE:
            raise Problem(Code.STORE_UNAVAILABLE)

        people = []
        host = np.zeros((len(grouped), MAX_PHOTOS, DIMENSIONS), dtype=np.float32)
        mask = np.zeros((len(grouped), MAX_PHOTOS), dtype=bool)
        for index, (person_id, group) in enumerate(grouped.items()):
            name = group[0].display_name
            if len(group) > MAX_PHOTOS or any(template.display_name != name for template in group):
                raise Problem(Code.STORE_UNAVAILABLE)
            people.append(_Person(person_id, name, tuple(template.photo_id for template in group)))
            mask[index, : len(group)] = True
            host[index, : len(group)] = [template.embedding for template in group]

        embeddings = torch.as_tensor(host, device=self.device)
        valid = torch.as_tensor(mask, device=self.device)
        invalid = self._invalid_norms(embeddings) & valid
        if bool(invalid.any().item()):
            raise Problem(Code.STORE_UNAVAILABLE)

        metadata = Snapshot(snapshot.revision, snapshot.expires_at, None)
        return _Matrix(metadata, tuple(people), embeddings, valid)

    def _queries(self, embeddings: list[torch.Tensor]) -> torch.Tensor:
        for embedding in embeddings:
            if (
                embedding.shape != (DIMENSIONS,)
                or embedding.dtype != torch.float32
                or embedding.device.type != self.device.type
                or (self.device.index is not None and embedding.device.index != self.device.index)
            ):
                raise Problem(Code.MODEL_UNAVAILABLE)
        queries = torch.stack(embeddings)
        if bool(self._invalid_norms(queries).any().item()):
            raise Problem(Code.MODEL_UNAVAILABLE)
        return queries

    @staticmethod
    def _invalid_norms(embeddings: torch.Tensor) -> torch.Tensor:
        norms = torch.linalg.vector_norm(embeddings, dim=-1)
        return ~torch.isfinite(norms) | ((norms - 1).abs() > _UNIT_NORM_TOLERANCE)

    @staticmethod
    def _retry(code: Code) -> dict:
        return {"status": "retry", "reason": code.value}

    @staticmethod
    def _search(
        people: tuple[_Person, ...],
        scores: torch.Tensor,
        photos: torch.Tensor,
        policy: Policy,
    ) -> dict:
        robust, worst_frames = scores.min(dim=0)
        count = min(3, int((robust >= policy.tau).sum().item()))
        leaders = robust.argsort(descending=True, stable=True)[:count]
        photo_indices = photos[worst_frames[leaders], leaders]
        return {
            "status": "results",
            "candidates": [
                people[person].candidate(photo, score)
                for person, photo, score in zip(
                    leaders.tolist(),
                    photo_indices.tolist(),
                    robust[leaders].tolist(),
                    strict=True,
                )
            ],
        }

    def _identify(
        self,
        people: tuple[_Person, ...],
        scores: torch.Tensor,
        photos: torch.Tensor,
        policy: Policy,
    ) -> dict:
        ranking = scores.argsort(dim=1, descending=True, stable=True)
        leaders = ranking[:, 0]
        if not bool((leaders == leaders[0]).all().item()):
            return self._retry(Code.UNSTABLE)
        top = scores.gather(1, ranking[:, :2])
        first = top[:, 0]
        if len(people) == 1:
            assert policy.tau_single is not None
            passed = first >= policy.tau_single
        else:
            assert policy.delta is not None
            second = top[:, 1]
            passed = (first >= policy.tau) & (first > second) & (first - second >= policy.delta)
        if not bool(passed.all().item()):
            return {"status": "unknown"}

        leader = int(leaders[0].item())
        robust, worst_frame = first.min(dim=0)
        photo = int(photos[worst_frame, leader].item())
        return {
            "status": "match",
            "accepted_frames": scores.size(0),
            "candidate": people[leader].candidate(photo, float(robust.item())),
        }
