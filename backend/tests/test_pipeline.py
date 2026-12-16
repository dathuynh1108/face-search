"""Pipeline selection and numerical gates without checkpoint loading."""

import json
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError

from face_search import calibration, live, vision
from face_search.domain import Code, Mode, Observation, Snapshot
from face_search.pipeline import DEFAULT_PIPELINE, Encoder, PipelineConfig, PoseFilter, Protocol

EXAMPLE = DEFAULT_PIPELINE.with_name("lvface-b-flip-pose.json")
POLICY = DEFAULT_PIPELINE.with_name("lvface-b-flip-pose.mps.experimental.json")


@pytest.fixture
def clean_env(monkeypatch):
    for key in ("FACE_PIPELINE_CONFIG", "FACE_ENCODER", "FACE_PROTOCOL", "FACE_POSE"):
        monkeypatch.delenv(key, raising=False)


def test_environment_and_explicit_file_select_same_pipeline(clean_env, monkeypatch):
    defaults = PipelineConfig.from_env()
    assert defaults.encoder is Encoder.ARCFACE
    assert defaults.protocol is Protocol.LEGACY
    assert defaults.pose_filter is PoseFilter.OFF
    assert defaults.gates_sha256 == calibration.LEGACY_GATES_SHA256

    monkeypatch.setenv("FACE_ENCODER", "lvface-b")
    monkeypatch.setenv("FACE_PROTOCOL", "flip")
    monkeypatch.setenv("FACE_POSE", "6drepnet-v1")
    previous = PipelineConfig.from_env()
    monkeypatch.setenv("FACE_PIPELINE_CONFIG", str(EXAMPLE))
    assert PipelineConfig.from_env() == previous
    assert previous.gates_sha256 == defaults.gates_sha256


@pytest.mark.parametrize(
    "key,value",
    [("FACE_ENCODER", "arcface"), ("FACE_PROTOCOL", "legacy"), ("FACE_POSE", "off")],
)
def test_explicit_file_rejects_conflicting_environment(clean_env, monkeypatch, key, value):
    monkeypatch.setenv("FACE_PIPELINE_CONFIG", str(EXAMPLE))
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=key):
        PipelineConfig.from_env()


@pytest.mark.parametrize(
    "group,key,value",
    [
        (None, "version", 2),
        (None, "version", True),
        (None, "encoder", "auraface"),
        (None, "detector_side", 640),
        ("detection", "min_score", 0.95),
        ("detection", "nms_iou", 1),
        ("capture", "min_luminance", 220),
        ("capture", "max_roll_deg", "10"),
        ("capture", "min_face_side_px", 0),
        ("capture", "min_laplacian_variance", float("nan")),
        ("pose", "identify", {"max_yaw_deg": 91, "max_pitch_deg": 30}),
        ("live", "max_faces", 7),
        ("live", "min_track_iou", 0),
        ("live", "max_gap_ms", -1),
    ],
)
def test_invalid_pipeline_cannot_start(clean_env, monkeypatch, tmp_path, group, key, value):
    data = json.loads(EXAMPLE.read_bytes())
    section = data[group] if group else data
    section[key] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data))
    monkeypatch.setenv("FACE_PIPELINE_CONFIG", str(path))
    with pytest.raises(ValidationError):
        PipelineConfig.from_env()


def test_sample_policy_requires_matching_runtime_and_gates(clean_env, monkeypatch, tmp_path):
    monkeypatch.setenv("FACE_PIPELINE_CONFIG", str(EXAMPLE))
    config = PipelineConfig.from_env()
    monkeypatch.setattr(calibration, "PIPELINE_ID", config.protocol.pipeline_id(config.encoder))
    monkeypatch.setattr(calibration, "POSE_FILTER", config.pose_filter)
    monkeypatch.setattr(calibration, "GATES_SHA256", config.gates_sha256)
    policies = calibration.Policies.load(POLICY, device="mps")
    assert all(policies.enabled(mode) for mode in Mode)
    identify = policies.configured(Mode.IDENTIFY)
    assert identify.kind is calibration.PolicyKind.EXPERIMENTAL
    assert (identify.rho, identify.tau, identify.tau_single, identify.delta) == (
        0.4,
        0.45,
        0.5,
        0.08,
    )
    assert not calibration.Policies.load(POLICY, device="cuda:0").enabled(Mode.IDENTIFY)

    old = json.loads(POLICY.read_bytes())
    del old["gates_sha256"]
    path = tmp_path / "old.json"
    path.write_text(json.dumps(old))
    assert calibration.Policies.load(path).enabled(Mode.IDENTIFY)
    data = json.loads(EXAMPLE.read_bytes())
    data["pose"]["identify"]["max_yaw_deg"] -= 1
    changed = PipelineConfig.model_validate_json(json.dumps(data))
    monkeypatch.setattr(calibration, "GATES_SHA256", changed.gates_sha256)
    for artifact in (POLICY, path):
        assert not calibration.Policies.load(artifact).enabled(Mode.IDENTIFY)


def test_capture_quality_uses_selected_luminance_and_sharpness(monkeypatch):
    data = json.loads(EXAMPLE.read_bytes())
    data["capture"].update(min_luminance=60, max_luminance=190, min_laplacian_variance=0)
    config = PipelineConfig.model_validate_json(json.dumps(data))
    monkeypatch.setattr(vision, "PIPELINE_CONFIG", config)
    camera = Mock(spec=vision.Vision)
    camera._gray_weights = torch.tensor([0.299, 0.587, 0.114])[:, None, None]
    for luminance, expected in [(50, Code.TOO_DARK), (200, Code.TOO_BRIGHT), (100, None)]:
        crop = torch.full((3, 8, 8), float(luminance))
        assert vision.Vision._quality(camera, crop) == expected


def test_detection_and_live_gates_apply_to_runtime(monkeypatch):
    data = json.loads(EXAMPLE.read_bytes())
    data["detection"].update(min_score=0.7, nms_iou=0.8)
    data["live"].update(min_track_iou=0.9, max_gap_ms=100)
    config = PipelineConfig.model_validate_json(json.dumps(data))
    monkeypatch.setattr(vision, "PIPELINE_CONFIG", config)
    boxes = torch.tensor([[0, 0, 10, 10], [2, 0, 12, 10]], dtype=torch.float32)
    assert vision.Vision._face_indices(boxes, torch.tensor([0.95, 0.75]), 2) == [0, 1]

    monkeypatch.setattr(live, "PIPELINE_CONFIG", config)
    clock = iter([0.0, 0.05, 0.2])
    monkeypatch.setattr(live, "monotonic", lambda: next(clock))
    camera = live.LiveSession(Mode.IDENTIFY)

    def track(x):
        obs = Observation((x, 0.1, 0.5, 0.5), Code.BLURRY)
        return camera.update([obs], Mock(), Snapshot(1, None, None))["faces"][0]["track_id"]

    assert [track(0.0), track(0.1), track(0.1)] == [1, 2, 3]
