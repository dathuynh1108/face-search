import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pydantic import SecretStr

from face_search.domain import ENCODER, PROTOCOL, Encoder, Protocol
from face_search.store import Store


@contextmanager
def _gallery(encoder: Encoder, protocol: Protocol = Protocol.LEGACY):
    dsn = os.environ.get("FACE_TEST_DSN")
    if not dsn:
        pytest.skip("FACE_TEST_DSN must point to a disposable PostgreSQL test database")
    schema = f"test_gallery_{uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        isolated = make_conninfo(
            dsn, options=f"-c search_path={schema},public -c timezone=Asia/Ho_Chi_Minh"
        )
        try:
            path = Path(__file__).resolve().parent.parent / "migrations" / "001_gallery.sql"
            with psycopg.connect(isolated, autocommit=True) as migration:
                migration.execute(path.read_text())
                if protocol is Protocol.LEGACY and encoder is Encoder.LVFACE_B:
                    migration.execute((path.parent / "optional" / "lvface_b.sql").read_text())
                else:
                    migration.execute(
                        "UPDATE gallery SET pipeline_id=%s WHERE id=1",
                        (protocol.pipeline_id(encoder),),
                    )

            yield SecretStr(isolated)
        finally:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture
def isolated_dsn():
    with _gallery(ENCODER, PROTOCOL) as dsn:
        yield dsn


@pytest.fixture
def migration_dsns():
    source_encoder = Encoder.LVFACE_B if ENCODER is Encoder.ARCFACE else Encoder.ARCFACE
    with _gallery(source_encoder) as source, _gallery(ENCODER, PROTOCOL) as target:
        yield source, target


@pytest.fixture
def db(isolated_dsn):
    def connect():
        return psycopg.connect(isolated_dsn.get_secret_value())

    return Store(isolated_dsn.get_secret_value(), b"test gallery hmac key"), connect
