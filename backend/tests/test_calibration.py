import json
import sys
from uuid import UUID

import pytest

from face_search.calibration import Policies, main
from face_search.domain import PIPELINE_ID, POSE_FILTER, Code, Mode, PoseFilter, Problem


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["calibration", *(str(arg) for arg in args)])
    main()


def test_experimental_cli_enables_three_independent_modes_only_when_explicit(
    monkeypatch,
    tmp_path,
):
    assert Policies.load(None).status(Mode.SEARCH, 1) == {
        "state": "uncalibrated",
        "policy_id": None,
    }
    output = tmp_path / "policy.json"
    run(
        monkeypatch,
        "experimental",
        "--output",
        output,
        "--policy-id",
        "demo-1",
        "--runtime",
        "mps",
        "--rho",
        "0.6",
        "--search-tau",
        "0.72",
        "--identify-tau",
        "0.75",
        "--identify-single-tau",
        "0.8",
        "--identify-delta",
        "0.08",
        "--verify-tau",
        "0.82",
    )
    assert Policies.load(output, device="cuda:0").status(Mode.SEARCH, 1)["state"] == "uncalibrated"
    policies = Policies.load(output, device="mps")
    for mode in Mode:
        assert policies.status(mode, 0) == {"state": "empty", "policy_id": None}
        assert policies.status(mode, 1000) == {
            "state": "ready",
            "policy_id": f"demo-1-{mode}",
            "policy_kind": "experimental",
        }
    assert policies.require(Mode.IDENTIFY, [1]).tau_single == 0.8
    assert policies.require(Mode.SEARCH, [1, 3, 5]).tau == 0.72
    with pytest.raises(Problem) as error:
        policies.require(Mode.VERIFY, [6])
    assert error.value.code is Code.NOT_CALIBRATED

    artifact = json.loads(output.read_bytes())
    assert artifact["pose_filter"] == POSE_FILTER
    other = PoseFilter.SIXD if POSE_FILTER == PoseFilter.OFF else PoseFilter.OFF
    output.write_text(json.dumps({**artifact, "pose_filter": other.value}))
    assert not Policies.load(output).enabled(Mode.IDENTIFY)
    legacy = {key: value for key, value in artifact.items() if key != "pose_filter"}
    output.write_text(json.dumps(legacy))
    assert Policies.load(output).enabled(Mode.IDENTIFY) == (POSE_FILTER is PoseFilter.OFF)
    artifact["modes"]["identify"].pop("tau_single")
    output.write_text(json.dumps(artifact))
    policies = Policies.load(output)
    assert policies.status(Mode.IDENTIFY, 1)["state"] == "uncalibrated"
    assert policies.status(Mode.SEARCH, 1)["state"] == "ready"
    artifact["pipeline_id"] = "wrong-pipeline"
    output.write_text(json.dumps(artifact))
    assert Policies.load(output).status(Mode.SEARCH, 1)["state"] == "uncalibrated"


def verify_data():
    person = str(UUID(int=1))
    other = str(UUID(int=2))
    return {
        "pipeline_id": PIPELINE_ID,
        "pose_filter": POSE_FILTER.value,
        "reference_source": "manual_enrollment",
        "runtime": "mps",
        "evaluation": "test fixture, no biometric claims",
        "cohorts": {
            "development": [str(UUID(int=3))],
            "calibration": [person, other],
            "held_out": [str(UUID(int=4))],
        },
        "galleries": {"target": {person: 2}},
        "attempts": [
            {
                "gallery": "target",
                "identity": person,
                "scores": [{person: 0.8}, {person: 0.92}, {person: 0.9}],
                "pair_cosines": [0.82, 0.85, 0.9],
            },
            {
                "gallery": "target",
                "identity": other,
                "scores": [{person: 0.74}, {person: 0.88}],
                "pair_cosines": [0.95],
            },
        ],
    }


def calibrate(monkeypatch, tmp_path, data, mode):
    source = tmp_path / "input.json"
    output = tmp_path / "policy.json"
    source.write_text(json.dumps(data))
    run(
        monkeypatch,
        "calibrate",
        "--input",
        source,
        "--output",
        output,
        "--policy-id",
        "synthetic-fixture",
        "--mode",
        mode.value,
        "--max-false-rate",
        0,
        "--max-retry-rate",
        0,
    )
    return output


def test_calibration_rejects_other_pose_filter(monkeypatch, tmp_path):
    data = verify_data()
    data["pose_filter"] = "off" if POSE_FILTER is PoseFilter.SIXD else "6drepnet-v1"
    with pytest.raises(SystemExit):
        calibrate(monkeypatch, tmp_path, data, Mode.VERIFY)
    assert not (tmp_path / "policy.json").exists()


def test_offline_verify_calibration_uses_attempt_floor(monkeypatch, tmp_path, capsys):
    output = calibrate(monkeypatch, tmp_path, verify_data(), Mode.VERIFY)
    policies = Policies.load(output)
    assert policies.status(Mode.SEARCH, 1)["state"] == "uncalibrated"
    assert policies.status(Mode.VERIFY, 30)["state"] == "ready"
    policy = policies.require(Mode.VERIFY, [2])
    assert 0.74 < policy.tau <= 0.8000001
    assert json.loads(capsys.readouterr().out) == {
        "attempts": 2,
        "genuine_attempts": 1,
        "impostor_attempts": 1,
        "genuine_completed": 1,
        "impostor_completed": 1,
        "correct": 1,
        "false": 0,
        "wrong_name": 0,
        "retries": 0,
    }


def test_policy_cli_does_not_overwrite_an_existing_artifact(monkeypatch, tmp_path):
    output = tmp_path / "policy.json"
    output.write_text("existing policy")
    with pytest.raises(SystemExit) as error:
        calibrate(monkeypatch, tmp_path, verify_data(), Mode.VERIFY)
    assert error.value.code == 2
    assert output.read_text() == "existing policy"
    assert not list(tmp_path.glob(".face-policy-*"))


def test_identify_calibrates_one_person_and_multi_person_independently(
    monkeypatch,
    tmp_path,
    capsys,
):
    data = verify_data()
    first, second = data["cohorts"]["calibration"]
    visitor = str(UUID(int=5))
    data["cohorts"]["calibration"].append(visitor)
    data["galleries"]["pair"] = {first: 1, second: 3}
    data["attempts"].extend(
        [
            {
                "gallery": "pair",
                "identity": first,
                "scores": [{first: 0.9, second: 0.7}] * 3,
                "pair_cosines": [0.95] * 3,
            },
            {
                "gallery": "pair",
                "identity": visitor,
                "scores": [{first: 0.9, second: 0.89}] * 3,
                "pair_cosines": [0.95] * 3,
            },
        ],
    )
    output = calibrate(monkeypatch, tmp_path, data, Mode.IDENTIFY)
    policies = Policies.load(output)
    assert 0.74 < policies.require(Mode.IDENTIFY, [2]).tau_single <= 0.8000001
    assert 0.01 < policies.require(Mode.IDENTIFY, [1, 3]).delta <= 0.2000001
    assert policies.status(Mode.IDENTIFY, 3)["state"] == "uncalibrated"
    assert json.loads(capsys.readouterr().out)["correct"] == 2


@pytest.mark.parametrize("invalid", ["shared identity", "held-out attempt", "incomplete scores"])
def test_calibration_rejects_leakage_and_incomplete_scores(monkeypatch, tmp_path, invalid):
    data = verify_data()
    if invalid == "shared identity":
        data["cohorts"]["held_out"].append(data["cohorts"]["calibration"][0])
    elif invalid == "held-out attempt":
        data["attempts"][0]["identity"] = data["cohorts"]["held_out"][0]
    else:
        data["attempts"][0]["scores"][0] = {}
    with pytest.raises(SystemExit) as error:
        calibrate(monkeypatch, tmp_path, data, Mode.VERIFY)
    assert error.value.code == 2
    assert not (tmp_path / "policy.json").exists()


def test_calibration_writes_no_policy_if_even_the_strictest_cutoff_fails(
    monkeypatch,
    tmp_path,
):
    data = verify_data()
    person = data["cohorts"]["calibration"][0]
    data["attempts"][1]["scores"] = [{person: 1.0}] * 2
    with pytest.raises(SystemExit) as error:
        calibrate(monkeypatch, tmp_path, data, Mode.VERIFY)
    assert error.value.code == 2
    assert not (tmp_path / "policy.json").exists()


def test_custom_gates_require_matching_scores_and_bind_generated_policy(monkeypatch, tmp_path):
    from face_search import calibration

    custom = "1" * 64
    monkeypatch.setattr(calibration, "GATES_SHA256", custom)
    data = verify_data()
    with pytest.raises(SystemExit):
        calibrate(monkeypatch, tmp_path, data, Mode.VERIFY)
    data["gates_sha256"] = calibration.LEGACY_GATES_SHA256
    with pytest.raises(SystemExit):
        calibrate(monkeypatch, tmp_path, data, Mode.VERIFY)
    data["gates_sha256"] = custom
    policy = calibrate(monkeypatch, tmp_path, data, Mode.VERIFY)
    assert json.loads(policy.read_bytes())["gates_sha256"] == custom
    assert Policies.load(policy).enabled(Mode.VERIFY)
    monkeypatch.setattr(calibration, "GATES_SHA256", calibration.LEGACY_GATES_SHA256)
    assert not Policies.load(policy).enabled(Mode.VERIFY)
