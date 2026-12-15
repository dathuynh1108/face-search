from datetime import UTC, datetime
from math import sqrt
from uuid import UUID

import numpy as np
import pytest
import torch

from face_search.calibration import CountRange, Policies, Policy, PolicyKind
from face_search.domain import DIMENSIONS, Code, Face, Mode, Problem, Snapshot, Template
from face_search.matching import Matcher


@pytest.fixture(scope="module")
def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    pytest.skip("GPU matching requires MPS or CUDA")


def vector(score, first=0, second=10):
    result = np.zeros(DIMENSIONS, dtype=np.float32)
    result[first] = score
    result[second] = sqrt(1 - score * score)
    return result


def face(device, embedding):
    return Face((0.0, 0.0, 1.0, 1.0), b"", b"", torch.tensor(embedding, device=device))


def template(person, photo, embedding):
    return Template(UUID(int=person), f"Person {person}", UUID(int=photo), embedding)


def policy(mode, *, rho=0.0, tau=0.0, delta=0.08, tau_single=0.7, photos=5):
    return Policy(
        policy_id=f"{mode}-test",
        kind=PolicyKind.EXPERIMENTAL,
        reference_source="manual_enrollment",
        aggregation="min_over_frames_max_over_photos",
        frame_count=3,
        precision="float32",
        runtime="mps",
        evaluation="synthetic test",
        gallery_people=CountRange(min=1, max=1 if mode is Mode.VERIFY else 1000),
        photos_per_person=CountRange(min=1, max=photos),
        rho=rho,
        tau=tau,
        delta=delta if mode is Mode.IDENTIFY else None,
        tau_single=tau_single if mode is Mode.IDENTIFY else None,
    )


def test_cpu_matcher_rejected():
    with pytest.raises(ValueError, match="MPS or CUDA"):
        Matcher(torch.device("cpu"), Policies())


def test_search_masks_padding_and_returns_distinct_people_in_uuid_order(device):
    matcher = Matcher(device, Policies({Mode.SEARCH: policy(Mode.SEARCH, tau=-1.0)}))
    q = face(device, vector(1.0))
    snapshot = Snapshot(
        1,
        None,
        [
            template(2, 3, vector(-0.5)),
            template(1, 2, vector(-0.5)),
            template(1, 1, vector(-0.5)),
            template(3, 4, vector(-0.9)),
            template(4, 5, vector(-1.0)),
        ],
    )
    result = matcher.decide(Mode.SEARCH, [q, q, Code.NO_FACE], snapshot)
    assert result["status"] == "results"
    assert [row["person_id"] for row in result["candidates"]] == [
        str(UUID(int=1)),
        str(UUID(int=2)),
        str(UUID(int=3)),
    ]
    assert result["candidates"][0]["photo_id"] == str(UUID(int=1))
    assert [row["score"] for row in result["candidates"]] == pytest.approx([-0.5, -0.5, -0.9])


def test_identify_rejects_close_competitor_beyond_five_top_photos(device):
    matcher = Matcher(device, Policies({Mode.IDENTIFY: policy(Mode.IDENTIFY, tau=0.7)}))
    q = face(device, vector(1.0))
    gallery = [
        template(1, i, vector(score))
        for i, score in enumerate((0.86, 0.84, 0.83, 0.82, 0.81), start=1)
    ]
    gallery.extend((template(2, 6, vector(0.80)), template(3, 7, vector(0.62))))
    assert matcher.decide(Mode.IDENTIFY, [q, q, q], Snapshot(1, None, gallery)) == {
        "status": "unknown",
    }


def test_identify_preserves_strict_lead_at_zero_gap_and_threshold_equality(device):
    matcher = Matcher(
        device,
        Policies({Mode.IDENTIFY: policy(Mode.IDENTIFY, tau=0.75, delta=0.0)}),
    )
    q = face(device, vector(1.0))
    first = template(1, 1, vector(0.75))
    tied = Snapshot(1, None, [first, template(2, 2, vector(0.75))])
    assert matcher.decide(Mode.IDENTIFY, [q, q, q], tied) == {"status": "unknown"}
    untied = Snapshot(2, None, [first, template(2, 2, vector(0.50))])
    assert matcher.decide(Mode.IDENTIFY, [q, q, q], untied)["status"] == "match"


def test_identify_checks_all_usable_frames_and_selects_earliest_worst_photo(device):
    matcher = Matcher(
        device,
        Policies({Mode.IDENTIFY: policy(Mode.IDENTIFY, tau=0.9, tau_single=1.0)}),
    )
    first = face(device, vector(1.0))
    second = face(device, vector(1.0, first=1))
    snapshot = Snapshot(
        1,
        None,
        [template(1, 1, vector(1.0, first=1)), template(1, 2, vector(1.0))],
    )
    assert matcher.decide(Mode.IDENTIFY, [first, second, Code.NO_FACE], snapshot) == {
        "status": "match",
        "accepted_frames": 2,
        "candidate": {
            "person_id": str(UUID(int=1)),
            "display_name": "Person 1",
            "photo_id": str(UUID(int=2)),
            "score": 1.0,
        },
    }


def test_capture_quality_priority_and_endpoint_pair_consistency(device):
    matcher = Matcher(device, Policies({Mode.IDENTIFY: policy(Mode.IDENTIFY, rho=0.5)}))
    snapshot = Snapshot(1, None, [template(1, 1, vector(1.0))])
    first = face(device, vector(1.0))
    middle = face(device, vector(sqrt(0.5), second=1))
    last = face(device, vector(1.0, first=1))
    assert matcher.decide(Mode.IDENTIFY, [Code.NO_FACE, Code.MULTIPLE_FACES, first], snapshot) == {
        "status": "retry",
        "reason": "MULTIPLE_FACES",
    }
    assert matcher.decide(Mode.IDENTIFY, [Code.BLURRY, first, Code.NO_FACE], snapshot) == {
        "status": "retry",
        "reason": "BLURRY",
    }
    assert matcher.decide(Mode.IDENTIFY, [first, middle, last], snapshot) == {
        "status": "retry",
        "reason": "UNSTABLE",
    }


def test_identify_retries_when_leader_changes_after_quality_and_consistency(device):
    matcher = Matcher(device, Policies({Mode.IDENTIFY: policy(Mode.IDENTIFY, rho=0.0)}))
    first = face(device, vector(1.0))
    second = face(device, vector(1.0, first=1))
    snapshot = Snapshot(
        1, None, [template(1, 1, vector(1.0)), template(2, 2, vector(1.0, first=1))]
    )
    assert matcher.decide(Mode.IDENTIFY, [first, second, Code.NO_FACE], snapshot) == {
        "status": "retry",
        "reason": "UNSTABLE",
    }


def test_verify_scores_target_only_and_leaves_gallery_cache_intact(device):
    matcher = Matcher(
        device,
        Policies({Mode.SEARCH: policy(Mode.SEARCH), Mode.VERIFY: policy(Mode.VERIFY, tau=0.5)}),
    )
    q = face(device, vector(1.0))
    frames = [q, q, q]
    assert matcher.decide(
        Mode.VERIFY,
        frames,
        Snapshot(1, None, [template(1, 1, vector(0.5))]),
    ) == {"status": "face_match", "accepted_frames": 3}
    assert matcher.cached is None

    gallery = Snapshot(1, None, [template(1, 1, vector(0.3)), template(2, 2, vector(1.0))])
    matcher.decide(Mode.SEARCH, frames, gallery)
    assert matcher.decide(
        Mode.VERIFY,
        frames,
        Snapshot(1, None, [gallery.templates[0]]),
    ) == {"status": "no_match", "accepted_frames": 3}
    assert matcher.cached == Snapshot(1, None, None)
    with pytest.raises(Problem) as error:
        matcher.decide(Mode.VERIFY, frames, gallery)
    assert error.value.code is Code.STORE_UNAVAILABLE


def test_cache_reuse_requires_revision_and_expiry_match(device):
    matcher = Matcher(device, Policies({Mode.SEARCH: policy(Mode.SEARCH)}))
    expiry = datetime(2027, 1, 1, tzinfo=UTC)
    q = face(device, vector(1.0))
    saved = matcher.decide(
        Mode.SEARCH,
        [q, q, q],
        Snapshot(1, expiry, [template(1, 1, vector(1.0))]),
    )
    metadata = Snapshot(1, expiry, None)
    assert matcher.cached == metadata
    assert matcher.decide(Mode.SEARCH, [q, q, q], metadata) == saved
    for stale in (Snapshot(2, expiry, None), Snapshot(1, None, None)):
        with pytest.raises(Problem) as error:
            matcher.decide(Mode.SEARCH, [q, q, q], stale)
        assert error.value.code is Code.GALLERY_CHANGED
    matcher.invalidate()
    assert matcher.cached is None
    with pytest.raises(Problem) as error:
        matcher.decide(Mode.SEARCH, [q, q, q], metadata)
    assert error.value.code is Code.GALLERY_CHANGED


def test_missing_policy_and_invalid_gpu_data_fail_closed(device):
    q = face(device, vector(1.0))
    snapshot = Snapshot(1, None, [template(1, 1, vector(1.0)), template(1, 2, vector(1.0))])
    for policies in (Policies(), Policies({Mode.IDENTIFY: policy(Mode.IDENTIFY, photos=1)})):
        with pytest.raises(Problem) as error:
            Matcher(device, policies).decide(Mode.IDENTIFY, [q, q, q], snapshot)
        assert error.value.code is Code.NOT_CALIBRATED

    matcher = Matcher(device, Policies({Mode.SEARCH: policy(Mode.SEARCH)}))
    bad_face = face(device, np.zeros(DIMENSIONS, dtype=np.float32))
    with pytest.raises(Problem) as error:
        matcher.decide(Mode.SEARCH, [q, q, bad_face], snapshot)
    assert error.value.code is Code.MODEL_UNAVAILABLE
    invalid = Snapshot(2, None, [template(1, 1, np.full(DIMENSIONS, np.nan, np.float32))])
    with pytest.raises(Problem) as error:
        matcher.decide(Mode.SEARCH, [q, q, q], invalid)
    assert error.value.code is Code.STORE_UNAVAILABLE


def test_full_gallery_against_offline_dot_product(device):
    rng = np.random.default_rng(19)
    embeddings = rng.normal(size=(1000, 5, DIMENSIONS)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=2, keepdims=True)
    queries = np.stack((embeddings[23, 0], embeddings[23, 1], embeddings[23, 2]))
    expected = (queries @ embeddings.reshape(-1, DIMENSIONS).T).reshape(3, 1000, 5)
    robust = expected.max(axis=-1).min(axis=0)
    indices = np.argsort(-robust, kind="stable")[:3]
    gallery = [
        template(person, person * 5 + photo, embeddings[person, photo])
        for person in range(1000)
        for photo in range(5)
    ]
    matcher = Matcher(device, Policies({Mode.SEARCH: policy(Mode.SEARCH, rho=-1.0, tau=-1.0)}))
    results = matcher.decide(
        Mode.SEARCH,
        [face(device, query) for query in queries],
        Snapshot(1, None, gallery[::-1]),
    )
    assert [candidate["person_id"] for candidate in results["candidates"]] == [
        str(UUID(int=int(person))) for person in indices
    ]
    assert [candidate["score"] for candidate in results["candidates"]] == pytest.approx(
        robust[indices],
        abs=2e-6,
    )


def test_gpu_search_matches_exact_pgvector_across_all_frames_and_people(db, device):
    """Use independent SQL scores for all 3×9 comparisons and the final shortlist."""
    from uuid import uuid4

    from pgvector import Vector
    from pgvector.psycopg import register_vector

    from face_search.domain import PIPELINE_ID

    store, connect = db
    rng = np.random.default_rng(2137)

    def unit():
        x = rng.normal(size=DIMENSIONS).astype(np.float32)
        return x / np.linalg.norm(x)

    for index, count in enumerate((1, 3, 5)):
        photos = [
            Face((0, 0, 1, 1), b"fixture", rng.bytes(32), torch.tensor(unit(), device=device))
            for _ in range(count)
        ]
        store.save(uuid4(), rng.bytes(32), f"Fixture {index}", None, photos)

    matcher = Matcher(device, Policies({Mode.SEARCH: policy(Mode.SEARCH, tau=-1.0, rho=-1.0)}))
    probes = [unit() for _ in range(3)]
    results = matcher.decide(Mode.SEARCH, [face(device, x) for x in probes], store.snapshot())
    with connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        register_vector(conn)
        rows = conn.execute(
            """
            WITH frames(seq, embedding) AS (
                VALUES (1, %s::vector), (2, %s::vector), (3, %s::vector)
            ), best AS (
                SELECT DISTINCT ON (seq, p.id)
                    seq, p.id AS person, f.id AS photo,
                    1 - (t.embedding <=> q.embedding) AS score
                FROM frames q CROSS JOIN templates t
                JOIN photos f ON t.photo_id = f.id
                JOIN people p ON p.id = f.person_id
                WHERE p.expires_at > transaction_timestamp() AND t.pipeline_id = %s
                ORDER BY seq, p.id, score DESC, f.id
            ), weakest AS (
                SELECT DISTINCT ON (person) person, photo, score
                FROM best ORDER BY person, score, seq
            )
            SELECT person, photo, score FROM weakest ORDER BY score DESC, person
            """,
            (*(Vector(x) for x in probes), PIPELINE_ID),
        ).fetchall()
    assert len(rows) == 3
    for candidate, (person_id, photo_id, similarity) in zip(
        results["candidates"], rows, strict=True
    ):
        assert candidate["person_id"] == str(person_id)
        assert candidate["photo_id"] == str(photo_id)
        assert candidate["score"] == pytest.approx(similarity, abs=1e-5)
