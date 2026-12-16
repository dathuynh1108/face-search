from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING
from uuid import UUID

from .pipeline import LIVE_FACE_LIMIT as LIVE_FACE_LIMIT
from .pipeline import PIPELINE_IDS as PIPELINE_IDS
from .pipeline import Encoder as Encoder
from .pipeline import PipelineConfig
from .pipeline import PoseFilter as PoseFilter
from .pipeline import Protocol as Protocol

if TYPE_CHECKING:
    import numpy as np
    import torch


PIPELINE_CONFIG = PipelineConfig.from_env()
GATES_SHA256 = PIPELINE_CONFIG.gates_sha256
ENCODER = PIPELINE_CONFIG.encoder
PROTOCOL = PIPELINE_CONFIG.protocol
POSE_FILTER = PIPELINE_CONFIG.pose_filter
PIPELINE_ID = PROTOCOL.pipeline_id(ENCODER)
CONSENT_VERSION = "pilot-v1"
MAX_PEOPLE = 1_000
MAX_PHOTOS = 5
DIMENSIONS = 512
type Box = tuple[float, float, float, float]


class Mode(StrEnum):
    SEARCH = "search"
    IDENTIFY = "identify"
    VERIFY = "verify"


class Code(StrEnum):
    BAD_MULTIPART = "BAD_MULTIPART"
    UNAUTHORIZED = "UNAUTHORIZED"
    ORIGIN_DENIED = "ORIGIN_DENIED"
    NOT_FOUND = "NOT_FOUND"
    DUPLICATE_IMAGE = "DUPLICATE_IMAGE"
    PHOTO_LIMIT = "PHOTO_LIMIT"
    GALLERY_LIMIT = "GALLERY_LIMIT"
    LAST_PHOTO = "LAST_PHOTO"
    KEY_REUSED = "KEY_REUSED"
    RESULT_REMOVED = "RESULT_REMOVED"
    GALLERY_CHANGED = "GALLERY_CHANGED"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    UNSUPPORTED_MEDIA = "UNSUPPORTED_MEDIA"
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_IMAGE = "INVALID_IMAGE"
    CONFIRMATION_REQUIRED = "CONFIRMATION_REQUIRED"
    NO_FACE = "NO_FACE"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    WEAK_DETECTION = "WEAK_DETECTION"
    FACE_TOO_SMALL = "FACE_TOO_SMALL"
    INVALID_LANDMARKS = "INVALID_LANDMARKS"
    TILTED_FACE = "TILTED_FACE"
    EXCESSIVE_YAW = "EXCESSIVE_YAW"
    EXCESSIVE_PITCH = "EXCESSIVE_PITCH"
    TOO_DARK = "TOO_DARK"
    TOO_BRIGHT = "TOO_BRIGHT"
    BLURRY = "BLURRY"
    UNSTABLE = "UNSTABLE"
    BUSY = "BUSY"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    STORE_UNAVAILABLE = "STORE_UNAVAILABLE"
    NOT_CALIBRATED = "NOT_CALIBRATED"
    TIMEOUT = "TIMEOUT"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class Problem(Exception):
    def __init__(self, code: Code, file_index: int | None = None):
        self.code = code
        self.file_index = file_index
        super().__init__(code.value)


@dataclass(frozen=True, slots=True)
class Upload:
    data: bytes
    mime: str


@dataclass(frozen=True, slots=True)
class Face:
    box: Box
    portrait: bytes
    content_mac: bytes
    embedding: torch.Tensor


@dataclass(frozen=True, slots=True)
class Observation:
    box: Box
    sample: Face | Code | None


@dataclass(frozen=True, slots=True)
class Template:
    person_id: UUID
    display_name: str
    photo_id: UUID
    embedding: np.ndarray


@dataclass(frozen=True, slots=True)
class Snapshot:
    revision: int
    expires_at: datetime | None
    templates: list[Template] | None
