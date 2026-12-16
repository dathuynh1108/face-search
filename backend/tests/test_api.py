"""Test HTTP rejection before inference and real model-to-database requests."""

import os
from pathlib import Path
from secrets import token_bytes, token_hex
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from face_search import calibration
from face_search.domain import ENCODER, PIPELINE_ID, PROTOCOL, Encoder, Protocol
from face_search.main import create_app
from face_search.service import Service
from face_search.settings import Settings

ORIGIN = "http://localhost:5173"
SERVER = "http://127.0.0.1:8100"
API = "/api/v1"
SOCKET_API = "ws://127.0.0.1:8100" + API
CONFIRM = {"consent_confirmed": "true"}
ENROLL = {**CONFIRM, "same_person_confirmed": "true"}
FIXTURES = Path(__file__).parent / "fixtures" / "synthetic"


def jpeg(number):
    data = (FIXTURES / f"photo-{number:02}.jpg").read_bytes()
    return "test.jpg", data, "image/jpeg"


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Reject invalid input before the worker needs a database or a GPU.
    service = Service(Settings("", token_hex(), token_bytes(32), tmp_path, None, "mps", (ORIGIN,)))
    monkeypatch.setattr(service, "_start", lambda: None)
    with TestClient(create_app(service), base_url=SERVER) as client:
        client.headers["Authorization"] = f"Bearer {service.settings.token}"
        yield client


@pytest.mark.parametrize(
    "origin,path",
    [(None, "/live"), ("https://example.invalid", "/live"), (ORIGIN, "/live?token=invalid")],
)
def test_live_requires_same_origin_and_rejects_query_tokens(client, origin, path):
    headers = {"origin": origin} if origin else {}
    with (
        pytest.raises(WebSocketDisconnect) as exc,
        client.websocket_connect(SOCKET_API + path, headers=headers),
    ):
        pytest.fail("unexpected handshake")
    assert exc.value.code == 1000  # Rejected before the handshake was accepted.


@pytest.mark.parametrize(
    "token,consent,code", [("wrong", True, 4401), (None, False, 4422), (None, "true", 4422)]
)
def test_live_requires_token_and_consent_before_capture(client, token, consent, code):
    with client.websocket_connect(SOCKET_API + "/live", headers={"origin": ORIGIN}) as live:
        live.send_json(
            {
                "token": token or client.headers["authorization"][7:],
                "consent_confirmed": consent,
                "mode": "identify",
            }
        )
        with pytest.raises(WebSocketDisconnect) as exc:
            live.receive_json()
        assert exc.value.code == code


def test_operator_access_and_error_redaction(client):
    token = client.headers.pop("Authorization")
    assert client.get("/health/live").json() == {"status": "ok"}
    response = client.get(API + "/people")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["request_id"] == response.headers["x-request-id"]
    assert UUID(response.headers["x-request-id"]).version == 4
    client.headers["Authorization"] = token
    for headers in ({"Origin": "https://example.org"}, {"Host": "example.org"}):
        assert client.get(API + "/people", headers=headers).status_code == 403
    for path in ("?q=a&q=b", "?token=redactme", "/redactme", "?limit=51"):
        response = client.get(API + "/people" + path)
        assert response.status_code == 422
        assert "redactme" not in response.text
        assert token not in response.text


def test_multipart_validation(client):
    path = API + "/identify"
    assert client.post(path, json={}).status_code == 415
    assert (
        client.post(
            path, headers={"Content-Type": "multipart/form-data"}, content=b"bad"
        ).status_code
        == 400
    )
    files = [("frames", jpeg(1))] * 3
    no_consent = client.post(path, files=files)
    assert no_consent.json()["error"]["code"] == "CONFIRMATION_REQUIRED"
    assert client.post(path, files=files[:2], data=CONFIRM).status_code == 422
    assert client.post(path, files=files, data={**CONFIRM, "extra": "field"}).status_code == 422
    assert (
        client.post(path, files=files, data={"consent_confirmed": ["true", "true"]}).status_code
        == 422
    )
    assert client.post(API + "/verify", files=files, data=CONFIRM).status_code == 422
    assert client.post(API + "/people", files={"photos": jpeg(0)}, data=ENROLL).status_code == 422
    files[1] = ("frames", ("private.jpg", bytes(1048577), "image/jpeg"))
    oversized = client.post(path, files=files, data=CONFIRM)
    assert oversized.status_code == 413
    assert oversized.json()["error"]["file_index"] == 1
    assert "private.jpg" not in oversized.text


@pytest.mark.parametrize("device,fallback", [("cpu", "0"), ("mps", "1"), ("auto", "0")])
def test_no_cpu_fallback(monkeypatch, device, fallback):
    monkeypatch.setenv("FACE_TOKEN", token_hex())
    monkeypatch.setenv("FACE_MAC_KEY", token_hex())
    monkeypatch.setenv("FACE_DEVICE", device)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", fallback)
    with pytest.raises(ValueError):
        Settings.from_env()


@pytest.mark.parametrize("reference_row", [0, 1])
def test_pretrained_gallery_round_trip(isolated_dsn, tmp_path, monkeypatch, reference_row):
    if not (models := os.getenv("FACE_TEST_MODELS")):
        pytest.skip("Set FACE_TEST_MODELS and FACE_TEST_DEVICE to run the trained GPU pipeline")
    device = os.environ["FACE_TEST_DEVICE"]
    reference = 4 * reference_row
    # LVFace-B ranks row 0 first but its weakest frame scores ~0.415.
    # Keep the same experimental cutoffs for both encoders and test the abstention.
    accepted = not (
        ENCODER is Encoder.LVFACE_B and reference_row == 0 and PROTOCOL is not Protocol.FLIP
    )
    policy = tmp_path / "policy.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "calibration",
            "experimental",
            "--output",
            str(policy),
            "--policy-id",
            "smoke",
            "--runtime",
            device,
            "--rho",
            "0.40",
            "--search-tau",
            "0.35",
            "--identify-tau",
            "0.45",
            "--identify-single-tau",
            "0.50",
            "--identify-delta",
            "0.08",
            "--verify-tau",
            "0.45",
        ],
    )
    calibration.main()
    settings = Settings(
        isolated_dsn.get_secret_value(),
        token_hex(),
        token_bytes(32),
        Path(models),
        policy,
        device,
        (ORIGIN,),
    )
    with TestClient(create_app(Service(settings)), base_url=SERVER) as client:
        client.headers.update({"Authorization": f"Bearer {settings.token}", "Origin": ORIGIN})

        def compare(mode, row, **fields):
            files = [("frames", jpeg(row * 4 + i)) for i in (1, 2, 3)]
            response = client.post(f"{API}/{mode}", files=files, data={**CONFIRM, **fields})
            assert response.status_code == 200, response.text
            return response.json()

        assert client.get("/health/ready").json() == {"status": "ready"}
        assert client.get(API + "/gallery").json()["pipeline_id"] == PIPELINE_ID
        assert compare("identify", 0) == {"status": "empty"}
        inspect = client.post(
            API + "/photos/inspect", files={"image": jpeg(reference)}, data=CONFIRM
        )
        assert len(inspect.json()["box"]) == 4
        data = {**ENROLL, "display_name": "Synthetic A"}
        headers = {"Idempotency-Key": str(uuid4())}

        def enroll():
            return client.post(
                API + "/people", files={"photos": jpeg(reference)}, data=data, headers=headers
            )

        created = enroll()
        assert created.status_code == 201, created.text
        assert enroll().json() == created.json()
        person = created.json()["person_id"]
        profile = f"{API}/people/{person}"
        cover = profile + "/photos/" + created.json()["added_photo_ids"][0]
        portrait = client.get(cover)
        assert portrait.headers["content-type"] == (
            "image/jpeg" if PROTOCOL is Protocol.LEGACY else "image/png"
        )
        assert portrait.content != jpeg(reference)[1]
        assert client.delete(cover).json()["error"]["code"] == "LAST_PHOTO"
        decision = compare("identify", reference_row)
        if accepted:
            assert decision["candidate"]["person_id"] == person
        else:
            assert decision == {"status": "unknown"}
        assert compare("identify", 3) == {"status": "unknown"}
        assert compare("search", reference_row)["candidates"][0]["person_id"] == person
        assert compare("search", 3)["candidates"] == []
        genuine = "face_match" if accepted else "no_match"
        for row, expected in ((reference_row, genuine), (3, "no_match")):
            assert compare("verify", row, person_id=person) == {
                "status": expected,
                "accepted_frames": 3,
            }
        with client.websocket_connect(SOCKET_API + "/live", headers={"origin": ORIGIN}) as live:
            live.send_json({"token": settings.token, "consent_confirmed": True, "mode": "identify"})
            assert live.receive_json() == {"ready": True}
            for i in (1, 2, 3):
                live.send_bytes(jpeg(reference + i)[1])
                face = live.receive_json()["faces"][0]
                outcome = "match" if accepted else "unknown"
                assert face["status"] == (outcome if i == 3 else "checking")
                if i == 3 and accepted:
                    assert face["candidate"]["person_id"] == person
                else:
                    assert face["candidate"] is None
            live.send_bytes(jpeg(13)[1])
            assert live.receive_json()["faces"][0]["candidate"] is None

        with client.websocket_connect(SOCKET_API + "/live", headers={"origin": ORIGIN}) as live:
            live.send_json({"token": settings.token, "consent_confirmed": True, "mode": "verify"})
            assert live.receive_json() == {"ready": True}
            with monkeypatch.context() as patch:

                def deny_query(*args, **kwargs):
                    pytest.fail("A verification preview read the gallery")

                patch.setattr(client.app.state.service.store, "snapshot", deny_query)
                live.send_bytes(jpeg(1)[1])
                face = live.receive_json()["faces"][0]
                assert face["status"] == "detected" and face["candidate"] is None

        added = client.post(
            profile + "/photos",
            files={"photos": jpeg(reference + 1)},
            data=ENROLL,
            headers={"Idempotency-Key": str(uuid4())},
        )
        assert added.status_code == 200, added.text
        assert client.get(profile).json()["photo_count"] == 2
        assert client.delete(cover).status_code == 204
        assert client.get(cover).status_code == 404
        assert client.delete(profile).status_code == 204
        assert client.get(profile).status_code == 404
        assert enroll().json()["error"]["code"] == "RESULT_REMOVED"
        assert compare("search", 0) == {"status": "empty"}
        with client.websocket_connect(SOCKET_API + "/live", headers={"origin": ORIGIN}) as live:
            live.send_json({"token": settings.token, "consent_confirmed": True, "mode": "search"})
            assert live.receive_json() == {"ready": True}
            live.send_bytes(jpeg(1)[1])
            face = live.receive_json()["faces"][0]
            assert face["status"] == "empty" and face["candidate"] is None
