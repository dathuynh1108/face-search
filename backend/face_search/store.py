import base64
import hmac
import json
import unicodedata
from datetime import UTC, datetime
from uuid import UUID, uuid4

import numpy as np
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row

from .domain import (
    CONSENT_VERSION,
    DIMENSIONS,
    MAX_PEOPLE,
    MAX_PHOTOS,
    PIPELINE_ID,
    Code,
    Face,
    Problem,
    Snapshot,
    Template,
)

_PERSON_SUMMARY = """
    SELECT p.id AS person_id, p.display_name, p.created_at, p.expires_at,
           f.photo_count, f.cover_photo_id
    FROM people AS p
    CROSS JOIN LATERAL (
        SELECT count(*) AS photo_count,
               (array_agg(id ORDER BY created_at, id))[1] AS cover_photo_id
        FROM photos
        WHERE person_id = p.id
    ) AS f
"""


class Store:
    def __init__(self, dsn: str, mac_key: bytes):
        self._dsn = dsn
        self._mac_key = mac_key

    def check(self) -> None:
        with self._connect() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            self._gallery_state(conn)
            dimension = conn.execute(
                """
                SELECT format_type(atttypid, atttypmod) AS embedding_type
                FROM pg_attribute
                WHERE attrelid = 'templates'::regclass
                  AND attname = 'embedding' AND NOT attisdropped
                """
            ).fetchone()
            if dimension is None or dimension["embedding_type"] != f"vector({DIMENSIONS})":
                raise Problem(Code.STORE_UNAVAILABLE)
            conn.execute(
                """
                SELECT p.id, p.display_name, p.created_at, p.expires_at,
                       f.id, f.person_id, f.content_mac, f.portrait, f.consent_version,
                       f.confirmed_at, f.created_at, t.photo_id, t.pipeline_id,
                       r.key, r.request_mac, r.http_status, r.person_id, r.photo_ids,
                       r.expires_at, r.removed
                FROM people AS p CROSS JOIN photos AS f CROSS JOIN templates AS t
                CROSS JOIN write_receipts AS r
                LIMIT 0
                """
            )
            self._check_templates(conn)

    def cleanup(self) -> None:
        with self._connect() as conn:
            self._gallery_state(conn, lock=True)
            if self._remove_expired(conn, self._now(conn)):
                self._advance(conn)

    def counts(self) -> tuple[int, int]:
        with self._connect() as conn:
            counts = conn.execute(
                """
                WITH active AS (
                    SELECT id FROM people WHERE expires_at > statement_timestamp()
                )
                SELECT (SELECT count(*) FROM active) AS people_count,
                       (SELECT count(*) FROM photos JOIN active ON active.id = photos.person_id)
                           AS photo_count
                """
            ).fetchone()
            return counts["people_count"], counts["photo_count"]

    def list_people(self, q: str | None, limit: int, cursor: str | None) -> dict:
        normalized = unicodedata.normalize("NFC", q) if q is not None else None
        if not 1 <= limit <= 50 or (normalized is not None and not 1 <= len(normalized) <= 80):
            raise Problem(Code.INVALID_INPUT)
        name_filter = normalized.casefold() if normalized is not None else ""
        after_time, after_id = (
            self._read_cursor(cursor, name_filter) if cursor is not None else (None, None)
        )
        with self._connect() as conn:
            rows = conn.execute(
                _PERSON_SUMMARY
                + """
                WHERE p.expires_at > statement_timestamp()
                  AND (%s::timestamptz IS NULL OR (p.created_at, p.id) < (%s, %s))
                ORDER BY p.created_at DESC, p.id DESC
                """,
                (after_time, after_time, after_id),
            )
            items = []
            for row in rows:
                if name_filter in self._fold_name(row["display_name"]):
                    items.append(self._utc_summary(row))
                    if len(items) > limit:
                        break
        next_cursor = None
        if len(items) > limit:
            items.pop()
            next_cursor = self._make_cursor(items[-1], name_filter)
        return {"items": items, "next_cursor": next_cursor}

    def person(self, person_id: UUID) -> dict:
        with self._connect() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            person = conn.execute(
                _PERSON_SUMMARY + " WHERE p.id = %s AND p.expires_at > transaction_timestamp()",
                (person_id,),
            ).fetchone()
            if person is None:
                raise Problem(Code.NOT_FOUND)
            person["photos"] = conn.execute(
                """
                SELECT id AS photo_id, created_at FROM photos
                WHERE person_id = %s ORDER BY created_at, id
                """,
                (person_id,),
            ).fetchall()
            for photo in person["photos"]:
                photo["created_at"] = photo["created_at"].astimezone(UTC)
            return self._utc_summary(person)

    def portrait(self, person_id: UUID, photo_id: UUID) -> bytes:
        with self._connect() as conn:
            photo = conn.execute(
                """
                SELECT f.portrait FROM photos AS f JOIN people AS p ON p.id = f.person_id
                WHERE p.id = %s AND f.id = %s AND p.expires_at > statement_timestamp()
                """,
                (person_id, photo_id),
            ).fetchone()
            if photo is None:
                raise Problem(Code.NOT_FOUND)
            return photo["portrait"]

    def check_duplicate(self, content_mac: bytes) -> None:
        with self._connect() as conn:
            duplicate = conn.execute(
                """
                SELECT 1 FROM photos AS f JOIN people AS p ON p.id = f.person_id
                WHERE f.content_mac = %s AND p.expires_at > statement_timestamp()
                """,
                (content_mac,),
            ).fetchone()
            if duplicate is not None:
                raise Problem(Code.DUPLICATE_IMAGE, file_index=0)

    def replay(self, key: UUID, request_mac: bytes) -> dict | None:
        with self._connect() as conn:
            return self._replay(conn, key, request_mac)

    def save(
        self,
        key: UUID,
        request_mac: bytes,
        display_name: str | None,
        person_id: UUID | None,
        faces: list[Face],
    ) -> dict:
        creating = person_id is None
        if creating != (display_name is not None) or not faces:
            raise Problem(Code.INVALID_INPUT)
        embeddings = [self._embedding(face) for face in faces]
        with self._connect() as conn:
            register_vector(conn)
            self._gallery_state(conn, lock=True)
            now = self._now(conn)
            receipt = self._replay(conn, key, request_mac, now)
            if receipt is not None:
                return receipt

            self._remove_expired(conn, now)
            self._check_templates(conn)
            self._check_capacity(conn, person_id, len(faces))
            self._check_batch_duplicates(conn, faces)
            if creating:
                person_id = uuid4()
                conn.execute(
                    """
                    INSERT INTO people (id, display_name, created_at, expires_at)
                    VALUES (%s, %s, %s, %s::timestamptz + interval '720 hours')
                    """,
                    (person_id, display_name, now, now),
                )

            photo_ids = [uuid4() for _ in faces]
            with conn.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO photos (id, person_id, content_mac, portrait, consent_version,
                                        confirmed_at, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        (
                            photo_id,
                            person_id,
                            face.content_mac,
                            face.portrait,
                            CONSENT_VERSION,
                            now,
                            now,
                        )
                        for photo_id, face in zip(photo_ids, faces, strict=True)
                    ),
                )
                cursor.executemany(
                    "INSERT INTO templates (photo_id, pipeline_id, embedding) VALUES (%s, %s, %s)",
                    (
                        (photo_id, PIPELINE_ID, embedding)
                        for photo_id, embedding in zip(photo_ids, embeddings, strict=True)
                    ),
                )
            conn.execute(
                """
                INSERT INTO write_receipts (key, request_mac, http_status, person_id, photo_ids,
                                            expires_at)
                VALUES (%s, %s, %s, %s, %s, %s::timestamptz + interval '24 hours')
                """,
                (key, request_mac, 201 if creating else 200, person_id, photo_ids, now),
            )
            self._advance(conn)
            return {"person_id": person_id, "added_photo_ids": photo_ids}

    def delete(self, person_id: UUID, photo_id: UUID | None = None) -> None:
        with self._connect() as conn:
            self._gallery_state(conn, lock=True)
            person = conn.execute(
                """
                SELECT id FROM people WHERE id = %s AND expires_at > statement_timestamp()
                """,
                (person_id,),
            ).fetchone()
            if person is None:
                raise Problem(Code.NOT_FOUND)
            if photo_id is None:
                self._tombstone(conn, [person_id])
                conn.execute("DELETE FROM people WHERE id = %s", (person_id,))
            else:
                self._delete_photo(conn, person_id, photo_id)
            self._check_templates(conn)
            self._advance(conn)

    def snapshot(self, person_id: UUID | None = None, cached: Snapshot | None = None) -> Snapshot:
        """Read a profile or the whole gallery. Only whole-gallery snapshots can be cached."""
        with self._connect() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            revision, now = self._gallery_state(conn)
            if (
                person_id is None
                and cached is not None
                and cached.revision == revision
                and (cached.expires_at is None or cached.expires_at > now)
            ):
                return Snapshot(revision=revision, expires_at=cached.expires_at, templates=None)

            register_vector(conn)
            query = """
                SELECT p.id AS person_id, p.display_name, p.expires_at,
                       f.id AS photo_id, t.pipeline_id, t.embedding
                FROM people AS p
                LEFT JOIN photos AS f ON f.person_id = p.id
                LEFT JOIN templates AS t ON t.photo_id = f.id
                WHERE p.expires_at > %s
            """
            if person_id is None:
                rows = conn.execute(query + " ORDER BY p.id, f.id", (now,), binary=True).fetchall()
            else:
                rows = conn.execute(
                    query + " AND p.id = %s ORDER BY f.id", (now, person_id), binary=True
                ).fetchall()
                if not rows:
                    raise Problem(Code.NOT_FOUND)

            expires_at = min((row["expires_at"].astimezone(UTC) for row in rows), default=None)
            templates = []
            for row in rows:
                embedding = row["embedding"]
                if embedding is None or row["pipeline_id"] != PIPELINE_ID:
                    raise Problem(Code.STORE_UNAVAILABLE)
                if isinstance(embedding, Vector):
                    embedding = embedding.to_numpy()
                templates.append(
                    Template(
                        person_id=row["person_id"],
                        display_name=row["display_name"],
                        photo_id=row["photo_id"],
                        embedding=embedding,
                    )
                )
            return Snapshot(revision=revision, expires_at=expires_at, templates=templates)

    def validate_snapshot(self, snapshot: Snapshot) -> None:
        with self._connect() as conn:
            revision, now = self._gallery_state(conn)
            if revision != snapshot.revision or (
                snapshot.expires_at is not None and snapshot.expires_at <= now
            ):
                raise Problem(Code.GALLERY_CHANGED)

    def _connect(self) -> Connection:
        return psycopg.connect(self._dsn, row_factory=dict_row, connect_timeout=5)

    def _gallery_state(self, conn: Connection, *, lock: bool = False) -> tuple[int, datetime]:
        query = (
            "SELECT revision, pipeline_id, statement_timestamp() AS now FROM gallery WHERE id = 1"
        )
        row = conn.execute(query + (" FOR UPDATE" if lock else "")).fetchone()
        if row is None or row["pipeline_id"] != PIPELINE_ID:
            raise Problem(Code.STORE_UNAVAILABLE)
        return row["revision"], row["now"]

    def _check_templates(self, conn: Connection) -> None:
        invalid = conn.execute(
            """
            SELECT 1 FROM people AS p
            LEFT JOIN photos AS f ON f.person_id = p.id
            LEFT JOIN templates AS t ON t.photo_id = f.id
            WHERE t.pipeline_id IS DISTINCT FROM %s
            LIMIT 1
            """,
            (PIPELINE_ID,),
        ).fetchone()
        if invalid is not None:
            raise Problem(Code.STORE_UNAVAILABLE)

    def _check_capacity(self, conn: Connection, person_id: UUID | None, count: int) -> None:
        if person_id is None:
            total = conn.execute("SELECT count(*) AS n FROM people").fetchone()["n"]
            if total >= MAX_PEOPLE:
                raise Problem(Code.GALLERY_LIMIT)
        else:
            person = conn.execute(
                "SELECT f.photo_count FROM people AS p CROSS JOIN LATERAL "
                "(SELECT count(*) AS photo_count FROM photos WHERE person_id = p.id) AS f "
                "WHERE p.id = %s",
                (person_id,),
            ).fetchone()
            if person is None:
                raise Problem(Code.NOT_FOUND)
            count += person["photo_count"]
        if count > MAX_PHOTOS:
            raise Problem(Code.PHOTO_LIMIT)

    def _check_batch_duplicates(self, conn: Connection, faces: list[Face]) -> None:
        rows = conn.execute(
            "SELECT content_mac FROM photos WHERE content_mac = ANY(%s::bytea[])",
            ([face.content_mac for face in faces],),
        )
        seen = {row["content_mac"] for row in rows}
        for index, face in enumerate(faces):
            if face.content_mac in seen:
                raise Problem(Code.DUPLICATE_IMAGE, file_index=index)
            seen.add(face.content_mac)

    def _replay(
        self, conn: Connection, key: UUID, request_mac: bytes, now: datetime | None = None
    ) -> dict | None:
        receipt = conn.execute(
            """
            SELECT r.request_mac, r.person_id, r.photo_ids, r.removed OR p.id IS NULL AS removed
            FROM write_receipts AS r
            CROSS JOIN (SELECT COALESCE(%s::timestamptz, statement_timestamp()) AS now) AS clock
            LEFT JOIN people AS p ON p.id = r.person_id AND p.expires_at > clock.now
            WHERE r.key = %s AND r.expires_at > clock.now
            """,
            (now, key),
        ).fetchone()
        if receipt is None:
            return None
        if receipt["removed"]:
            raise Problem(Code.RESULT_REMOVED)
        if not hmac.compare_digest(receipt["request_mac"], request_mac):
            raise Problem(Code.KEY_REUSED)
        return {"person_id": receipt["person_id"], "added_photo_ids": receipt["photo_ids"]}

    def _delete_photo(self, conn: Connection, person_id: UUID, photo_id: UUID) -> None:
        owned = conn.execute("SELECT id FROM photos WHERE person_id = %s", (person_id,)).fetchall()
        if all(photo["id"] != photo_id for photo in owned):
            raise Problem(Code.NOT_FOUND)
        if len(owned) == 1:
            raise Problem(Code.LAST_PHOTO)
        self._tombstone(conn, [person_id], photo_id)
        conn.execute("DELETE FROM photos WHERE person_id = %s AND id = %s", (person_id, photo_id))

    def _remove_expired(self, conn: Connection, now: datetime) -> bool:
        conn.execute("DELETE FROM write_receipts WHERE expires_at <= %s", (now,))
        expired = conn.execute("SELECT id FROM people WHERE expires_at <= %s", (now,)).fetchall()
        if not expired:
            return False
        person_ids = [row["id"] for row in expired]
        self._tombstone(conn, person_ids)
        conn.execute("DELETE FROM people WHERE id = ANY(%s::uuid[])", (person_ids,))
        return True

    def _tombstone(
        self, conn: Connection, person_ids: list[UUID], photo_id: UUID | None = None
    ) -> None:
        conn.execute(
            """
            UPDATE write_receipts
            SET removed = true, request_mac = NULL, http_status = NULL,
                person_id = NULL, photo_ids = NULL
            WHERE NOT removed AND person_id = ANY(%s::uuid[])
              AND (%s::uuid IS NULL OR %s = ANY(photo_ids))
            """,
            (person_ids, photo_id, photo_id),
        )

    def _make_cursor(self, row: dict, name_filter: str) -> str:
        payload = json.dumps([row["created_at"].astimezone(UTC).isoformat(), str(row["person_id"])])
        data = payload.encode()
        signature = self._cursor_mac(name_filter, data)
        return base64.urlsafe_b64encode(signature + data).decode().rstrip("=")

    def _read_cursor(self, cursor: str, name_filter: str) -> tuple[datetime, UUID]:
        try:
            if not 1 <= len(cursor) <= 256:
                raise ValueError
            data = base64.b64decode(
                cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True
            )
            signature, payload = data[:32], data[32:]
            if base64.urlsafe_b64encode(data).decode().rstrip("=") != cursor:
                raise ValueError
            if not hmac.compare_digest(signature, self._cursor_mac(name_filter, payload)):
                raise ValueError
            created_at, person_id = json.loads(payload)
            return datetime.fromisoformat(created_at), UUID(person_id)
        except (ValueError, TypeError) as exc:
            raise Problem(Code.INVALID_INPUT) from exc

    def _cursor_mac(self, name_filter: str, payload: bytes) -> bytes:
        return hmac.digest(
            self._mac_key, b"cursor-v1\0" + name_filter.encode() + b"\0" + payload, "sha256"
        )

    @staticmethod
    def _fold_name(text: str) -> str:
        return unicodedata.normalize("NFC", text).casefold()

    @staticmethod
    def _utc_summary(row: dict) -> dict:
        row["created_at"] = row["created_at"].astimezone(UTC)
        row["expires_at"] = row["expires_at"].astimezone(UTC)
        return row

    @staticmethod
    def _embedding(face: Face) -> np.ndarray:
        vector = face.embedding.detach().cpu().numpy().astype(np.float32, copy=False)
        if vector.shape != (DIMENSIONS,) or not np.isclose(
            np.linalg.norm(vector), 1, rtol=0, atol=1e-4
        ):
            raise Problem(Code.MODEL_UNAVAILABLE)
        return vector

    @staticmethod
    def _now(conn: Connection) -> datetime:
        return conn.execute("SELECT statement_timestamp() AS now").fetchone()["now"]

    @staticmethod
    def _advance(conn: Connection) -> None:
        conn.execute("UPDATE gallery SET revision = revision + 1 WHERE id = 1")
