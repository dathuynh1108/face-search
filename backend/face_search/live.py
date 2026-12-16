"""Short-lived face tracks for one authenticated camera connection."""

from collections import Counter
from dataclasses import dataclass
from time import monotonic

from .calibration import FRAME_COUNT
from .domain import PIPELINE_CONFIG, Box, Code, Face, Mode, Observation, Problem, Snapshot
from .matching import Matcher


@dataclass(slots=True)
class _Track:
    number: int
    box: Box
    history: list[Face]


def _overlap(a: Box, b: Box) -> float:
    x, y, w, h = a
    u, v, s, t = b
    intersection = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))
    return intersection / (w * h + s * t - intersection)


class LiveSession:
    """Associate unambiguous adjacent boxes only. Never carry a name forward."""

    def __init__(self, mode: Mode) -> None:
        self.mode = mode
        self._tracks: list[_Track] = []
        self._number = 0
        self._revision: int | None = None
        self._last_frame = 0.0

    def update(self, observations: list[Observation], matcher: Matcher, snapshot: Snapshot) -> dict:
        live = PIPELINE_CONFIG.live
        now = monotonic()
        if now - self._last_frame > live.max_gap_ms / 1000 or self._revision != snapshot.revision:
            self._tracks.clear()
        self._last_frame = now
        self._revision = snapshot.revision

        # If a track splits, merges, or disappears, collect fresh evidence.
        links = [
            [track for track in self._tracks if _overlap(item.box, track.box) >= live.min_track_iou]
            for item in observations
        ]
        count = Counter(track.number for group in links for track in group)
        self._tracks = []
        faces = []
        for item, group in zip(observations, links, strict=True):
            if len(group) == 1 and count[group[0].number] == 1:
                track = group[0]
                track.box = item.box
            else:
                self._number += 1
                track = _Track(self._number, item.box, [])
            self._tracks.append(track)
            label = self._classify(track, item, matcher, snapshot)
            faces.append({"track_id": track.number, "box": item.box, **label})
        return {"faces": faces}

    @staticmethod
    def _classify(track: _Track, item: Observation, matcher: Matcher, snapshot: Snapshot) -> dict:
        if not isinstance(item.sample, Face):
            track.history.clear()
            if item.sample is None:
                return {"status": "empty" if snapshot.templates == [] else "unavailable"}
            return {"status": "quality", "reason": item.sample}

        track.history.append(item.sample)
        if len(track.history) < FRAME_COUNT:
            return {"status": "checking"}
        try:
            decision = matcher.decide(Mode.IDENTIFY, track.history, snapshot)
        except Problem as exc:
            if exc.code is Code.NOT_CALIBRATED:
                return {"status": "unavailable"}
            raise
        finally:
            track.history.pop(0)
        if decision["status"] == "match":
            return {"status": "match", "candidate": decision["candidate"]}
        # An unstable leader is never strong enough for a name on a moving frame.
        return {"status": "unknown"}
