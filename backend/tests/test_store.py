from concurrent.futures import ThreadPoolExecutor
from datetime import UTC
from hashlib import sha256
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import numpy as np
import psycopg
import pytest
import torch

from face_search import store as store_module
from face_search.domain import DIMENSIONS, Code, Face, Problem
from face_search.store import Store


def mac(label: str) -> bytes:
    return sha256(label.encode()).digest()


def face(label: str, *, portrait: bytes = b"portrait") -> Face:
    embedding = torch.zeros(DIMENSIONS, dtype=torch.float32)
    embedding[0] = 1
    return Face(
        box=(0.1, 0.2, 0.3, 0.4), portrait=portrait, content_mac=mac(label), embedding=embedding
    )


def create(store: Store, name: str, *labels: str) -> dict:
    return store.save(uuid4(), mac(name), name, None, [face(label) for label in labels])


def assert_problem(expected: Code, callback, *args, **kwargs) -> Problem:
    with pytest.raises(Problem) as caught:
        callback(*args, **kwargs)
    assert caught.value.code == expected
    return caught.value


def test_lvface_setup_rejects_an_existing_gallery(db):
    store, connect = db
    create(store, "Existing", "photo")
    migration = Path(__file__).parents[1] / "migrations" / "optional" / "lvface_b.sql"
    with connect() as conn, pytest.raises(psycopg.errors.RaiseException, match="unused gallery"):
        conn.execute(migration.read_text())
    store.check()
    assert store.counts() == (1, 1)


def test_registration_replay_and_scoped_reads(db):
    store, connect = db
    store.check()
    assert store.counts() == (0, 0)
    key = uuid4()
    alice = store.save(
        key, mac("enroll"), "Álice", None, [face("first"), face("second", portrait=b"second")]
    )
    assert store.replay(key, mac("enroll")) == alice
    assert store.save(key, mac("enroll"), "Álice", None, [face("first"), face("second")]) == alice
    assert_problem(Code.KEY_REUSED, store.replay, key, mac("changed"))

    alice_id = alice["person_id"]
    first, second = alice["added_photo_ids"]
    detail = store.person(alice_id)
    assert [photo["photo_id"] for photo in detail["photos"]] == sorted([first, second])
    assert detail["photo_count"] == 2
    assert detail["cover_photo_id"] == min(first, second)
    assert (detail["expires_at"] - detail["created_at"]).days == 30
    assert detail["created_at"].tzinfo == UTC
    assert detail["expires_at"].tzinfo == UTC
    assert all(photo["created_at"].tzinfo == UTC for photo in detail["photos"])
    assert store.portrait(alice_id, second) == b"second"

    append_key = uuid4()
    appended = store.save(append_key, mac("append"), None, alice_id, [face("third")])
    assert appended["person_id"] == alice_id
    assert store.person(alice_id)["expires_at"] == detail["expires_at"]
    bob = create(store, "Bob", "bob")
    assert_problem(Code.NOT_FOUND, store.portrait, bob["person_id"], first)
    assert_problem(Code.NOT_FOUND, store.delete, bob["person_id"], first)
    assert_problem(Code.LAST_PHOTO, store.delete, bob["person_id"], bob["added_photo_ids"][0])
    assert store.counts() == (2, 4)
    with connect() as conn:
        statuses = dict(conn.execute("SELECT key, http_status FROM write_receipts"))
        assert (statuses[key], statuses[append_key]) == (201, 200)


def test_duplicate_batch_and_failed_insert_leave_no_partial_rows(db):
    store, _ = db
    existing = create(store, "First", "existing")
    assert_problem(Code.DUPLICATE_IMAGE, store.check_duplicate, mac("existing"))

    key = uuid4()
    problem = assert_problem(
        Code.DUPLICATE_IMAGE,
        store.save,
        key,
        mac("mixed"),
        None,
        existing["person_id"],
        [face("new"), face("existing")],
    )
    assert problem.file_index == 1
    problem = assert_problem(
        Code.DUPLICATE_IMAGE,
        store.save,
        key,
        mac("repeated"),
        "Rejected",
        None,
        [face("same"), face("same")],
    )
    assert problem.file_index == 1
    with pytest.raises(psycopg.errors.CheckViolation):
        store.save(
            key, mac("bad-write"), "Rejected", None, [face("valid"), face("empty", portrait=b"")]
        )
    assert store.counts() == (1, 1)
    assert store.replay(key, mac("bad-write")) is None
    store.check()


def test_filter_literal_unicode_and_keyset_cursor(db):
    store, connect = db
    first = create(store, "Âm_100%", "one")["person_id"]
    second = create(store, "Âm_200%", "two")["person_id"]
    create(store, "Am_100%", "three")
    create(store, "ÂmX100%", "four")
    with connect() as conn:
        conn.execute("UPDATE people SET created_at = statement_timestamp() - interval '1 day'")

    page1 = store.list_people("ÂM_", 1, None)
    assert [item["person_id"] for item in page1["items"]] == [max(first, second)]
    assert page1["next_cursor"]
    page2 = store.list_people("âm_", 1, page1["next_cursor"])
    assert [item["person_id"] for item in page2["items"]] == [min(first, second)]
    assert page2["next_cursor"] is None
    literal_percent = store.list_people("100%", 10, None)
    assert len(literal_percent["items"]) == 3
    assert_problem(Code.INVALID_INPUT, store.list_people, "âm", 1, page1["next_cursor"])
    assert_problem(Code.INVALID_INPUT, store.list_people, "ÂM_", 1, "?" + page1["next_cursor"])
    assert_problem(Code.INVALID_INPUT, store.list_people, None, 1, "")


def test_concurrent_same_key_replays_original_result(db):
    store, _ = db
    key = uuid4()
    gate = Barrier(2, timeout=10)

    def submit():
        gate.wait()
        return store.save(key, mac("same request"), "Concurrent", None, [face("same")])

    with ThreadPoolExecutor(max_workers=2) as pool:
        one, two = list(pool.map(lambda _: submit(), range(2)))
    assert one == two
    assert store.counts() == (1, 1)
    assert store.snapshot().revision == 1


def test_concurrent_writes_are_serialized_at_photo_limit(db):
    store, _ = db
    target = create(store, "Four photos", "one", "two", "three", "four")["person_id"]
    gate = Barrier(2, timeout=10)

    def append(label):
        gate.wait()
        try:
            store.save(uuid4(), mac(label), None, target, [face(label)])
        except Problem as problem:
            return problem.code
        return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(append, ["five", "six"]))
    assert outcomes.count(None) == 1
    assert outcomes.count(Code.PHOTO_LIMIT) == 1
    assert store.counts() == (1, 5)
    assert store.snapshot().revision == 2


def test_gallery_limit_uses_active_people(db, monkeypatch):
    store, connect = db
    monkeypatch.setattr(store_module, "MAX_PEOPLE", 1)
    first = create(store, "First", "reused")["person_id"]
    assert_problem(Code.GALLERY_LIMIT, create, store, "Second", "second")
    with connect() as conn:
        conn.execute(
            """
            UPDATE people SET created_at = statement_timestamp() - interval '2 days',
                              expires_at = statement_timestamp() - interval '1 day'
            WHERE id = %s
            """,
            (first,),
        )
    store.check_duplicate(mac("reused"))
    second = create(store, "Second", "reused")["person_id"]
    assert first != second
    assert_problem(Code.NOT_FOUND, store.person, first)
    assert store.counts() == (1, 1)


def test_deletion_cascades_and_tombstones_only_related_receipts(db):
    store, connect = db
    first_key, second_key = uuid4(), uuid4()
    created = store.save(first_key, mac("original"), "Owner", None, [face("initial")])
    person_id = created["person_id"]
    added = store.save(second_key, mac("additional"), None, person_id, [face("additional")])
    removed_photo = added["added_photo_ids"][0]
    loaded = store.snapshot()
    assert len(loaded.templates) == 2

    store.delete(person_id, removed_photo)
    assert_problem(Code.NOT_FOUND, store.portrait, person_id, removed_photo)
    assert_problem(Code.NOT_FOUND, store.delete, person_id, removed_photo)
    assert_problem(Code.GALLERY_CHANGED, store.validate_snapshot, loaded)
    assert_problem(Code.RESULT_REMOVED, store.replay, second_key, mac("additional"))
    assert store.replay(first_key, mac("original")) == created

    store.delete(person_id)
    assert_problem(Code.NOT_FOUND, store.delete, person_id)
    assert_problem(Code.RESULT_REMOVED, store.replay, first_key, mac("original"))
    assert store.counts() == (0, 0)
    with connect() as conn:
        assert conn.execute("SELECT count(*) FROM templates").fetchone() == (0,)
        assert conn.execute(
            """
            SELECT count(*) FROM write_receipts
            WHERE removed AND num_nulls(person_id, photo_ids, request_mac, http_status) = 4
            """
        ).fetchone() == (2,)


def test_cache_rechecks_expiry_and_verify_loads_only_its_subject(db):
    store, connect = db
    key = uuid4()
    person_id = store.save(key, mac("expires"), "Expiring person", None, [face("short")])[
        "person_id"
    ]
    other = create(store, "Other person", "other")["person_id"]
    with connect() as conn:
        conn.execute(
            "UPDATE people SET expires_at = statement_timestamp() + interval '1 second' WHERE id = %s",
            (person_id,),
        )

    cached = store.snapshot()
    assert len(cached.templates) == 2
    assert store.snapshot(cached=cached).templates is None
    scoped = store.snapshot(person_id=other, cached=cached)
    assert [template.person_id for template in scoped.templates] == [other]
    np.testing.assert_array_equal(scoped.templates[0].embedding, face("fixture").embedding.numpy())
    with connect() as conn:
        conn.execute("SELECT pg_sleep(1)")

    assert_problem(Code.GALLERY_CHANGED, store.validate_snapshot, cached)
    store.validate_snapshot(scoped)
    reloaded = store.snapshot(cached=cached)
    assert reloaded.revision == cached.revision
    assert [template.person_id for template in reloaded.templates] == [other]
    assert_problem(Code.NOT_FOUND, store.snapshot, person_id=person_id)
    assert_problem(Code.RESULT_REMOVED, store.replay, key, mac("expires"))
    store.cleanup()
    assert store.snapshot().revision == cached.revision + 1
    assert_problem(Code.RESULT_REMOVED, store.replay, key, mac("expires"))
    store.cleanup()
    assert store.snapshot().revision == cached.revision + 1


def test_expired_receipt_allows_key_reuse(db):
    store, connect = db
    key = uuid4()
    original = store.save(key, mac("old request"), "Original", None, [face("old photo")])
    with connect() as conn:
        conn.execute(
            "UPDATE write_receipts SET expires_at = statement_timestamp() - interval '1 second'"
            " WHERE key = %s",
            (key,),
        )
    assert store.replay(key, mac("old request")) is None
    fresh = store.save(key, mac("new request"), "Fresh", None, [face("new photo")])
    assert fresh["person_id"] != original["person_id"]
    assert store.replay(key, mac("new request")) == fresh
    assert store.counts() == (2, 2)


@pytest.mark.parametrize("corruption", ["missing", "wrong_pipeline"])
def test_missing_or_incompatible_template_blocks_matching(db, corruption):
    store, connect = db
    record = create(store, "Corrupt enrollment", "photo")
    with connect() as conn:
        (photo_id,) = record["added_photo_ids"]
        if corruption == "missing":
            conn.execute("DELETE FROM templates WHERE photo_id = %s", (photo_id,))
        else:
            conn.execute(
                "UPDATE templates SET pipeline_id = 'other' WHERE photo_id = %s", (photo_id,)
            )
    assert_problem(Code.STORE_UNAVAILABLE, store.check)
    assert_problem(Code.STORE_UNAVAILABLE, store.snapshot)
    assert_problem(Code.STORE_UNAVAILABLE, store.snapshot, person_id=record["person_id"])
