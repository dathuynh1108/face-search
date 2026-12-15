import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pydantic import SecretStr

from face_search.domain import ENCODER, Encoder
from face_search.store import Store


@contextmanager
def _gallery(encoder: Encoder):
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
                if encoder is Encoder.LVFACE_B:
                    migration.execute((path.parent / "optional" / "lvface_b.sql").read_text())

            yield SecretStr(isolated)
        finally:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture
def isolated_dsn():
    with _gallery(ENCODER) as dsn:
        yield dsn


@pytest.fixture
def migration_dsns():
    with _gallery(Encoder.ARCFACE) as source, _gallery(Encoder.LVFACE_B) as target:
        yield source, target


@pytest.fixture
def db(isolated_dsn):
    def connect():
        return psycopg.connect(isolated_dsn.get_secret_value())

    return Store(isolated_dsn.get_secret_value(), b"test gallery hmac key"), connect
