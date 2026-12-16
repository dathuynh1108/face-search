from uuid import UUID

import cv2
import numpy as np
import pytest

from face_search.benchmark_capture import classify, webcam_upload
from face_search.domain import Code
from face_search.vision import Vision


@pytest.mark.parametrize(
    ("truth", "outcome"),
    [(UUID(int=7), "correct"), (UUID(int=5), "false_name"), (None, "false_name")],
)
def test_classify_match_uses_serialized_candidate_id(truth, outcome):
    response = {"status": "match", "candidate": {"person_id": str(UUID(int=7))}}
    assert classify(response, truth) == outcome


def test_capture_preserves_abstention_and_retry():
    assert classify({"status": "unknown"}, UUID(int=7)) == "unknown"
    response = {"status": "retry", "reason": Code.FACE_TOO_SMALL.value}
    assert classify(response, None) == "retry_FACE_TOO_SMALL"


@pytest.mark.parametrize("ext", [".jpg", ".png"])
def test_capture_prepares_webcam_jpeg_without_upscaling(ext):
    ok, data = cv2.imencode(ext, np.full((19, 22, 3), 64, np.uint8))
    assert ok
    upload = webcam_upload(data.tobytes())
    assert upload.data.startswith(b"\xff\xd8\xff")
    assert Vision._decode(upload, webcam=True, index=0).shape == (19, 22, 3)
