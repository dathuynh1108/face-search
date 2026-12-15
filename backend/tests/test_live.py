"""The temporal association window belongs to a single camera connection."""

from unittest.mock import Mock

from face_search.domain import Code, Face, Mode, Observation, Snapshot
from face_search.live import LiveSession
from face_search.matching import Matcher

A = (0.1, 0.2, 0.3, 0.5)
B = (0.6, 0.2, 0.3, 0.5)


def test_track_order_ambiguity_and_history(monkeypatch):
    matcher = Mock(spec=Matcher)
    matcher.decide.return_value = {"status": "match", "candidate": {"display_name": "Fixture"}}
    camera = LiveSession(Mode.IDENTIFY)
    time = [1]
    monkeypatch.setattr("face_search.live.monotonic", lambda: time[0])

    def feed(*boxes, revision=0):
        observations = [Observation(box, Face(box, b"", b"", Mock())) for box in boxes]
        return camera.update(observations, matcher, Snapshot(revision, None, None))["faces"]

    first = feed(A, B)
    assert all(item["status"] == "checking" for item in first)
    second = feed(B, A)
    assert first[0]["track_id"] == second[1]["track_id"]
    assert not matcher.decide.called
    assert all(item["status"] == "match" for item in feed(A, B))
    assert feed(A, A)[0]["status"] == "checking"
    assert feed(A)[0]["status"] == "checking"
    feed(A)
    assert feed(A)[0]["status"] == "match"
    assert feed() == []
    assert feed(A)[0]["status"] == "checking"
    feed(A)
    assert feed(A, revision=2)[0]["status"] == "checking"
    feed(A, revision=2)
    time[0] += 2
    assert feed(A, revision=2)[0]["status"] == "checking"


def test_bad_quality_drops_history_and_unknown_has_no_identity():
    matcher = Mock(spec=Matcher)
    matcher.decide.return_value = {"status": "retry", "reason": "UNSTABLE"}
    camera = LiveSession(Mode.SEARCH)

    def feed(sample):
        return camera.update([Observation(A, sample)], matcher, Snapshot(0, None, None))["faces"][0]

    good = Face(A, b"", b"", Mock())
    feed(good)
    feed(good)
    assert feed(Code.BLURRY)["reason"] == Code.BLURRY
    assert feed(good)["status"] == "checking"
    assert feed(good)["status"] == "checking"
    result = feed(good)
    assert result["status"] == "unknown"
    assert "candidate" not in result
