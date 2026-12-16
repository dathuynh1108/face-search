import os
from io import BytesIO
from pathlib import Path
from secrets import token_bytes, token_hex
from uuid import uuid4

import psycopg
import pytest
import torch
from PIL import Image

from face_search import reembed, store
from face_search.domain import ENCODER, PIPELINE_IDS, Code, Encoder, Face, Problem
from face_search.settings import Settings


def test_migration_rejects_mismatched_keys_before_connecting(tmp_path):
    target = Settings("", token_hex(), token_bytes(32), tmp_path, None, "mps", ())
    with pytest.raises(reembed.MigrationError, match="MAC key"):
        reembed.migrate(target, "", token_bytes(32), apply=True)


def _sample(index: int) -> Face:
    path = Path(__file__).parent / "fixtures" / "synthetic" / f"photo-{index:02}.jpg"
    buffer = BytesIO()
    with Image.open(path) as img:
        img.resize((112, 112)).save(buffer, format="PNG" if index == 1 else "JPEG")
    # A sentinel vector makes accidental copying of the source embedding observable.
    vector = torch.zeros(512)
    vector[0] = 1
    return Face((0, 0, 1, 1), buffer.getvalue(), token_bytes(32), vector)


def test_reembed_gpu_migration(migration_dsns, monkeypatch):
    if not os.getenv("FACE_TEST_MODELS"):
        pytest.skip("Set FACE_TEST_MODELS and FACE_TEST_DEVICE")
    source, target = migration_dsns
    key = token_bytes(32)
    settings = Settings(
        target.get_secret_value(),
        token_hex(),
        key,
        Path(os.environ["FACE_TEST_MODELS"]),
        None,
        os.environ["FACE_TEST_DEVICE"],
        (),
    )
    src = store.Store(source.get_secret_value(), key)
    dst = store.Store(settings.dsn, key)
    request_key, digest = uuid4(), token_bytes(32)
    first, second = _sample(0), _sample(1)
    with monkeypatch.context() as patch:
        source_encoder = Encoder.LVFACE_B if ENCODER is Encoder.ARCFACE else Encoder.ARCFACE
        patch.setattr(store, "PIPELINE_ID", PIPELINE_IDS[source_encoder])
        enrolled = src.save(request_key, digest, "Two references", None, [first, second])
        expired = src.save(uuid4(), token_bytes(32), "Expired", None, [_sample(4)])
        with psycopg.connect(source.get_secret_value()) as conn:
            conn.execute(
                """
                UPDATE people SET created_at=now()-interval '31 days',
                    expires_at=now()-interval '1 day' WHERE id=%s
            """,
                (expired["person_id"],),
            )

    def run(*, apply):
        return reembed.migrate(settings, source.get_secret_value(), key, apply=apply)

    vision = reembed.load_vision(settings)
    monkeypatch.setattr(reembed, "load_vision", lambda _: vision)
    assert run(apply=False) == (1, 2)
    assert dst.counts() == (0, 0)

    with monkeypatch.context() as patch:

        def change_source(*args):
            with psycopg.connect(source.get_secret_value()) as conn:
                conn.execute("UPDATE gallery SET revision=revision+1")
            return vision

        patch.setattr(reembed, "load_vision", change_source)
        with pytest.raises(reembed.MigrationError, match="Source gallery changed"):
            run(apply=True)
        assert dst.counts() == (0, 0)

    with monkeypatch.context() as patch:
        original = reembed._publish

        def fail_after_insert(*args):
            original(*args)
            raise RuntimeError("injected failure")

        patch.setattr(reembed, "_publish", fail_after_insert)
        with pytest.raises(RuntimeError, match="injected failure"):
            run(apply=True)
        assert dst.snapshot().revision == 0
        assert dst.counts() == (0, 0)

    assert run(apply=True) == (1, 2)
    assert dst.replay(request_key, digest) == enrolled
    assert dst.person(enrolled["person_id"]) == src.person(enrolled["person_id"])
    assert dst.counts() == (1, 2)
    snapshot = dst.snapshot()
    assert snapshot.revision == 1
    assert {t.photo_id for t in snapshot.templates} == set(enrolled["added_photo_ids"])
    assert all(abs(t.embedding[0]) < 1 for t in snapshot.templates)
    with pytest.raises(Problem) as error:
        dst.check_duplicate(first.content_mac)
    assert error.value.code is Code.DUPLICATE_IMAGE
    with pytest.raises(reembed.MigrationError, match="unused"):
        run(apply=True)
