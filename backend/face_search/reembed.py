"""Re-encode active ArcFace portraits in a fresh LVFace-B gallery. Dry-run by default."""

import argparse
import hmac
import os
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from itertools import batched

import numpy as np
import psycopg
import torch
from pgvector.psycopg import register_vector
from PIL import Image
from psycopg.rows import namedtuple_row

from .artifacts import load_vision
from .domain import (
    CONSENT_VERSION,
    ENCODER,
    MAX_PEOPLE,
    MAX_PHOTOS,
    PIPELINE_IDS,
    Encoder,
    Problem,
)
from .settings import Settings
from .vision import Vision

SOURCE = PIPELINE_IDS[Encoder.ARCFACE]
TARGET = PIPELINE_IDS[Encoder.LVFACE_B]


class MigrationError(Exception):
    """A check failed. Messages contain no profile or connection details."""


@dataclass(repr=False)
class _Enrollment:
    people: list[tuple]
    photos: list[tuple]
    receipts: list[tuple]


def _read(conn: psycopg.Connection) -> _Enrollment:
    with conn.cursor(row_factory=namedtuple_row) as cur:
        people = cur.execute("""
            SELECT id, display_name, created_at, expires_at FROM people
            WHERE expires_at > transaction_timestamp() ORDER BY id
        """).fetchall()
        photos = cur.execute("""
            SELECT f.id, f.person_id, f.content_mac, f.portrait, f.consent_version,
                   f.confirmed_at, f.created_at
            FROM photos f JOIN people p ON p.id = f.person_id
            WHERE p.expires_at > transaction_timestamp() ORDER BY f.id
        """).fetchall()
        receipts = cur.execute("""
            SELECT key, request_mac, http_status, person_id, photo_ids, expires_at, removed
            FROM write_receipts WHERE expires_at > transaction_timestamp()
              AND (removed OR person_id IN (
                  SELECT id FROM people WHERE expires_at > transaction_timestamp()
              )) ORDER BY key
        """).fetchall()
    return _Enrollment(people, photos, receipts)


def _source(conn: psycopg.Connection) -> tuple[int, _Enrollment]:
    state = conn.execute("SELECT pipeline_id, revision FROM gallery WHERE id=1").fetchone()
    if not state or state[0] != SOURCE:
        raise MigrationError("Expected an ArcFace source gallery.")
    data = _read(conn)
    if not 1 <= len(data.people) <= MAX_PEOPLE:
        raise MigrationError("The source is empty or exceeds the gallery limit.")
    ids = defaultdict(set)
    for photo in data.photos:
        if photo.consent_version != CONSENT_VERSION:
            raise MigrationError("Incompatible enrollment consent version.")
        ids[photo.person_id].add(photo.id)
    if any(not 1 <= len(ids[person.id]) <= MAX_PHOTOS for person in data.people):
        raise MigrationError("Invalid number of photos per profile.")
    if any(not r.removed and not set(r.photo_ids) <= ids[r.person_id] for r in data.receipts):
        raise MigrationError("A live receipt references a missing photo.")
    count = conn.execute(
        "SELECT count(*) FROM templates WHERE pipeline_id=%s AND photo_id=ANY(%s::uuid[])",
        (SOURCE, [f.id for f in data.photos]),
    ).fetchone()[0]
    if count != len(data.photos):
        raise MigrationError("Missing or incompatible source templates.")
    return state[1], data


def _check_empty(conn: psycopg.Connection) -> None:
    if not conn.execute(
        """
        SELECT 1 FROM gallery WHERE id=1 AND pipeline_id=%s AND revision=0
          AND NOT EXISTS (SELECT 1 FROM people) AND NOT EXISTS (SELECT 1 FROM photos)
          AND NOT EXISTS (SELECT 1 FROM templates) AND NOT EXISTS (SELECT 1 FROM write_receipts)
    """,
        (TARGET,),
    ).fetchone():
        raise MigrationError("The destination must be an unused LVFace-B gallery.")


@torch.inference_mode()
def _encode(vision: Vision, photos: list[tuple]) -> np.ndarray:
    vectors = []
    for batch in batched(photos, 3):
        crops = []
        for photo in batch:
            # These JPEGs already contain aligned RGB faces. A second alignment moves landmarks.
            with Image.open(BytesIO(photo.portrait), formats=["JPEG"]) as image:
                if image.size != (112, 112) or image.mode != "RGB":
                    raise MigrationError("Expected a 112 by 112 RGB enrollment portrait.")
                rgb = torch.from_numpy(np.array(image, copy=True))
                crops.append(rgb.to(vision.device, dtype=torch.float32).permute(2, 0, 1))
        encoded = vision._encode(crops)
        singles = torch.cat([vision._encode([crop]) for crop in crops])
        if not ((singles * encoded).sum(dim=1) > 0.99999).all():
            raise MigrationError("Single and batched embeddings disagree.")
        vectors.append(encoded.cpu().numpy())
    return np.concatenate(vectors)


def _publish(conn: psycopg.Connection, data: _Enrollment, vectors: np.ndarray) -> None:
    register_vector(conn)
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO people (id, display_name, created_at, expires_at) VALUES (%s,%s,%s,%s)",
            data.people,
        )
        cur.executemany(
            """
            INSERT INTO photos (id, person_id, content_mac, portrait, consent_version,
                                confirmed_at, created_at) VALUES (%s,%s,%s,%s,%s,%s,%s)
        """,
            data.photos,
        )
        cur.executemany(
            "INSERT INTO templates (photo_id, pipeline_id, embedding) VALUES (%s,%s,%s)",
            [(f.id, TARGET, v) for f, v in zip(data.photos, vectors, strict=True)],
        )
        cur.executemany(
            """
            INSERT INTO write_receipts (key, request_mac, http_status, person_id, photo_ids,
                                        expires_at, removed) VALUES (%s,%s,%s,%s,%s,%s,%s)
        """,
            data.receipts,
        )
    stored = conn.execute(
        "SELECT photo_id, pipeline_id, embedding FROM templates ORDER BY photo_id", binary=True
    ).fetchall()
    if (
        _read(conn) != data
        or [(row[0], row[1]) for row in stored] != [(f.id, TARGET) for f in data.photos]
        or not np.array_equal(np.stack([row[2].to_numpy() for row in stored]), vectors)
    ):
        raise MigrationError("Destination verification failed.")
    conn.execute("UPDATE gallery SET revision=revision+1 WHERE id=1")


def migrate(
    settings: Settings, source_dsn: str, source_key: bytes, *, apply: bool
) -> tuple[int, int]:
    if ENCODER is not Encoder.LVFACE_B:
        raise MigrationError("Select FACE_ENCODER=lvface-b.")
    # MACs were computed over full uploads, which cannot be recovered from the aligned crops.
    if not hmac.compare_digest(source_key, settings.mac_key):
        raise MigrationError("Both galleries must use the same upload MAC key.")
    with (
        psycopg.connect(source_dsn, connect_timeout=3) as src,
        psycopg.connect(settings.dsn, connect_timeout=3) as dst,
    ):
        src.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        dst.execute("SET TRANSACTION READ ONLY")
        _check_empty(dst)
        revision, data = _source(src)

    # Do GPU work outside both transactions. Recheck enrollment and expiry under the writer locks.
    vectors = _encode(load_vision(settings), data.photos)
    if apply:
        with (
            psycopg.connect(source_dsn, connect_timeout=3) as src,
            psycopg.connect(settings.dsn, connect_timeout=3) as dst,
        ):
            src.execute("SET LOCAL lock_timeout='3s'")
            src.execute("SELECT revision FROM gallery WHERE id=1 FOR SHARE")
            dst.execute("SET LOCAL lock_timeout='3s'")
            dst.execute("SELECT revision FROM gallery WHERE id=1 FOR UPDATE")
            _check_empty(dst)
            if _source(src) != (revision, data):
                raise MigrationError("Source gallery changed. Retry the migration.")
            _publish(dst, data, vectors)
    return len(data.people), len(data.photos)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--apply", action="store_true", help="Commit the verified copy")
    args = parser.parse_args()
    try:
        people, photos = migrate(
            Settings.from_env(),
            os.environ["FACE_SOURCE_DATABASE_URL"],
            bytes.fromhex(os.environ["FACE_SOURCE_MAC_KEY"]),
            apply=args.apply,
        )
    except MigrationError as exc:
        parser.exit(1, f"{exc}\n")
    except KeyError as exc:
        parser.exit(1, f"Missing environment variable {exc.args[0]}.\n")
    except (OSError, ValueError, RuntimeError, Problem, psycopg.Error) as exc:
        # Database errors may contain connection details, portrait bytes and names.
        parser.exit(1, f"Migration failed ({type(exc).__name__}).\n")
    action = "Committed" if args.apply else "Dry run completed for"
    print(f"{action} {people} profiles and {photos} LVFace-B templates.")


if __name__ == "__main__":
    main()
