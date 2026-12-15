"""Public response bodies. Embeddings stay behind the API boundary."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from .domain import LIVE_FACE_LIMIT, Code


class DTO(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorDetail(DTO):
    code: Code
    message: str
    file_index: int | None = None


class ErrorResponse(DTO):
    error: ErrorDetail
    request_id: UUID


class Health(DTO):
    status: Literal["ok", "ready", "unavailable"]


class ModeStatus(DTO):
    state: Literal["empty", "ready", "uncalibrated", "unavailable"]
    policy_id: str | None
    policy_kind: Literal["experimental", "calibrated"] | None = None


class Modes(DTO):
    search: ModeStatus
    identify: ModeStatus
    verify: ModeStatus


class GalleryStatus(DTO):
    people_count: int
    photo_count: int
    max_people: int
    max_photos_per_person: int
    pipeline_id: str
    modes: Modes


class PersonSummary(DTO):
    person_id: UUID
    display_name: str
    photo_count: int
    cover_photo_id: UUID
    created_at: datetime
    expires_at: datetime


class Photo(DTO):
    photo_id: UUID
    created_at: datetime


class PersonDetail(PersonSummary):
    photos: list[Photo]


class PersonPage(DTO):
    items: list[PersonSummary]
    next_cursor: str | None


class WriteResult(DTO):
    person_id: UUID
    added_photo_ids: list[UUID]


type Unit = Annotated[float, Field(ge=0, le=1)]


class Inspection(DTO):
    box: tuple[Unit, Unit, Unit, Unit]


class Candidate(DTO):
    person_id: UUID
    display_name: str
    photo_id: UUID
    score: float = Field(ge=-1, le=1)


class Results(DTO):
    status: Literal["results"]
    candidates: list[Candidate] = Field(max_length=3)


class Match(DTO):
    status: Literal["match"]
    accepted_frames: Literal[2, 3]
    candidate: Candidate


class Verified(DTO):
    status: Literal["face_match", "no_match"]
    accepted_frames: Literal[2, 3]


class Empty(DTO):
    status: Literal["empty"]


class Unknown(DTO):
    status: Literal["unknown"]


class Retry(DTO):
    status: Literal["retry"]
    reason: Code


class LiveFace(DTO):
    track_id: int = Field(ge=1)
    box: tuple[Unit, Unit, Unit, Unit]
    status: Literal["checking", "match", "unknown", "quality", "empty", "unavailable", "detected"]
    candidate: Candidate | None = None
    reason: Code | None = None


class LiveFrame(DTO):
    faces: list[LiveFace] = Field(max_length=LIVE_FACE_LIMIT)
