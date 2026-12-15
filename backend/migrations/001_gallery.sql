BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE gallery (
    id smallint PRIMARY KEY CHECK (id = 1),
    pipeline_id text NOT NULL,
    revision bigint NOT NULL DEFAULT 0 CHECK (revision >= 0)
);

CREATE TABLE people (
    id uuid PRIMARY KEY,
    display_name text NOT NULL CHECK (char_length(display_name) BETWEEN 1 AND 80),
    created_at timestamptz NOT NULL,
    expires_at timestamptz NOT NULL CHECK (expires_at > created_at)
);

CREATE TABLE photos (
    id uuid PRIMARY KEY,
    person_id uuid NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    content_mac bytea NOT NULL UNIQUE CHECK (octet_length(content_mac) = 32),
    portrait bytea NOT NULL CHECK (octet_length(portrait) > 0),
    consent_version text NOT NULL,
    confirmed_at timestamptz NOT NULL,
    created_at timestamptz NOT NULL
);

CREATE TABLE templates (
    photo_id uuid PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    pipeline_id text NOT NULL,
    embedding vector(512) NOT NULL,
    CHECK (abs(sqrt(-(embedding <#> embedding)) - 1) <= 0.0001)
);

CREATE TABLE write_receipts (
    key uuid PRIMARY KEY,
    request_mac bytea,
    http_status smallint,
    person_id uuid,
    photo_ids uuid[],
    expires_at timestamptz NOT NULL,
    removed boolean NOT NULL DEFAULT false,
    CHECK (
        (removed AND num_nulls(request_mac, http_status, person_id, photo_ids) = 4)
        OR (
            NOT removed
            AND num_nonnulls(request_mac, http_status, person_id, photo_ids) = 4
            AND octet_length(request_mac) = 32
            AND http_status IN (200, 201)
            AND cardinality(photo_ids) BETWEEN 1 AND 5
        )
    )
);

CREATE INDEX people_created_idx ON people (created_at DESC, id DESC);
CREATE INDEX people_expiration_idx ON people (expires_at);
CREATE INDEX photos_person_created_idx ON photos (person_id, created_at, id);
CREATE INDEX write_receipts_expiration_idx ON write_receipts (expires_at);

INSERT INTO gallery (id, pipeline_id) VALUES (1, 'retina-r50-arc-ir100-v1');

COMMIT;
