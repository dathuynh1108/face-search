"""Validated, process-wide face pipeline settings and capture provenance."""

import hashlib
import json
import os
from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_PIPELINE = Path(__file__).resolve().parent.parent / "config" / "pipeline.json"
LIVE_FACE_LIMIT = 6


class Encoder(StrEnum):
    ARCFACE = "arcface"
    AURAFACE = "auraface"
    LVFACE_B = "lvface-b"


class PoseFilter(StrEnum):
    OFF = "off"
    SIXD = "6drepnet-v1"


class Protocol(StrEnum):
    LEGACY = "legacy"
    SINGLE = "single"
    FLIP = "flip"

    def supports(self, encoder: Encoder) -> bool:
        return self is not Protocol.FLIP or encoder is not Encoder.AURAFACE

    def pipeline_id(self, encoder: Encoder) -> str:
        if not self.supports(encoder):
            raise ValueError("AuraFace supports single or legacy preprocessing")
        original = PIPELINE_IDS[encoder]
        if self is Protocol.LEGACY:
            return original
        return f"{original.removesuffix('-v1')}-{self.value}-v2"


PIPELINE_IDS = {
    Encoder.ARCFACE: "retina-r50-arc-ir100-v1",
    Encoder.AURAFACE: "retina-r50-aura-ir100-v1",
    Encoder.LVFACE_B: "retina-r50-lvface-b-glint360k-v1",
}


class _Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)


class Detection(_Config):
    min_score: float = Field(gt=0, le=1)
    nms_iou: float = Field(ge=0, lt=1)


class Capture(_Config):
    min_score: float = Field(gt=0, le=1)
    min_face_side_px: int = Field(gt=0)
    min_eye_distance_px: int = Field(gt=0)
    max_roll_deg: float = Field(ge=0, le=90)
    min_luminance: float = Field(ge=0, le=255)
    max_luminance: float = Field(ge=0, le=255)
    min_laplacian_variance: float = Field(ge=0)


class PoseLimits(_Config):
    max_yaw_deg: float = Field(ge=0, le=90)
    max_pitch_deg: float = Field(ge=0, le=180)


class Pose(_Config):
    enrollment: PoseLimits
    verify: PoseLimits
    identify: PoseLimits
    search: PoseLimits


class Live(_Config):
    max_faces: int = Field(ge=1, le=LIVE_FACE_LIMIT)
    min_track_iou: float = Field(gt=0, le=1)
    max_gap_ms: int = Field(gt=0)


class PipelineConfig(_Config):
    version: int = Field(ge=1, le=1)
    encoder: Encoder
    protocol: Protocol
    pose_filter: PoseFilter
    detection: Detection
    capture: Capture
    pose: Pose
    live: Live

    @model_validator(mode="after")
    def validate_pipeline(self) -> Self:
        if not self.protocol.supports(self.encoder):
            raise ValueError("Unsupported encoder protocol")
        if self.detection.min_score > self.capture.min_score:
            raise ValueError("Detection score must not exceed the capture cutoff")
        if self.capture.min_luminance >= self.capture.max_luminance:
            raise ValueError("Luminance limits must be increasing")
        return self

    @classmethod
    def from_env(cls) -> Self:
        selected = os.getenv("FACE_PIPELINE_CONFIG")
        path = Path(selected) if selected is not None else DEFAULT_PIPELINE
        config = cls.model_validate_json(path.read_bytes())
        if selected is not None:
            for key, choice in (
                ("FACE_ENCODER", config.encoder),
                ("FACE_PROTOCOL", config.protocol),
                ("FACE_POSE", config.pose_filter),
            ):
                if key in os.environ and os.environ[key] != choice.value:
                    raise ValueError(f"{key} conflicts with FACE_PIPELINE_CONFIG")
            return config

        return cls.model_validate(
            {
                **config.model_dump(),
                "encoder": Encoder(os.getenv("FACE_ENCODER", config.encoder)),
                "protocol": Protocol(os.getenv("FACE_PROTOCOL", config.protocol)),
                "pose_filter": PoseFilter(os.getenv("FACE_POSE", config.pose_filter)),
            }
        )

    @property
    def gates_sha256(self) -> str:
        # Model identity and pose filter are checked separately in each artifact.
        gates = self.model_dump(mode="json", exclude={"encoder", "protocol", "pose_filter"})
        canonical = json.dumps(gates, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()
