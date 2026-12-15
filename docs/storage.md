# Photo storage, transactions, and vector search

## Storage and search

PostgreSQL with [pgvector](https://github.com/pgvector/pgvector) is the source of truth. The runtime batches exact dot-product search over unit vectors on the GPU. Exact cosine search in pgvector serves as an offline reference. A local gallery supports up to 1,000 people with five photos each and 512 dimensions per vector. At `4d + 8` bytes per pgvector value, 5,000 vectors occupy 10,280,000 bytes, about 9.80 MiB, before accounting for SQL rows, indexes, photos, WAL, and copies. Query latency needs to be measured separately.

| Option | Advantages | When to revisit |
| --- | --- | --- |
| Exact search in PostgreSQL | Stores the person, photos, and embeddings in one transaction. Scans every template to find the true runner-up. | Measure the query plan and p95 latency at the target load. |
| pgvector HNSW | Keeps the data in PostgreSQL and reduces the number of vectors examined. | Evaluate if exact search still exceeds the latency budget after optimization. Measure identity-level recall and the effect of filters. |
| Elasticsearch | Supports [kNN and exact search](https://www.elastic.co/docs/solutions/search/vector/knn), sharding, filters, and integration with existing search infrastructure. | Consider when load, scale, or combined queries justify keeping a second index in sync. |

Verify fetches the one to five templates for a single person by ID and scores that set directly. Planning requires no connection to or changes on existing company PostgreSQL or Elasticsearch clusters.

## Proposed schema

Each demo installation has a dedicated database and one gallery. Run a migration to create the extension, tables, indexes, and the singleton `gallery` row before starting the API. Verify the PostgreSQL version, extension version, and required functions in the target environment. Schema changes run through migrations.

| Table | Main fields and constraints |
| --- | --- |
| `gallery` | `id smallint PK CHECK (id=1)`, `pipeline_id text`, and `revision bigint`, incremented after each transaction that changes the gallery. Lock the row to serialize writes to this small gallery. |
| `people` | `id uuid PK`, `display_name text` of 1–80 characters, `created_at timestamptz`, and `expires_at timestamptz > created_at`. Duplicate display names are allowed. |
| `photos` | `id uuid PK`, `person_id uuid FK people ON DELETE CASCADE`, `content_mac bytea UNIQUE`, `portrait bytea` for a 112×112 JPEG, `consent_version text`, `confirmed_at timestamptz`, and `created_at timestamptz`. |
| `templates` | `photo_id uuid PK FK photos ON DELETE CASCADE`, `pipeline_id text`, and `embedding vector(512)`. The norm must be within 10⁻⁴ of one. |
| `write_receipts` | `key uuid PK`, `request_mac bytea`, `http_status smallint`, `person_id uuid`, `photo_ids uuid[]`, `expires_at timestamptz`, and `removed boolean`. When a receipt is marked removed, retain only its key, expiry, and removal flag. |

All fields are required except receipt fields cleared when `removed=true`. Add B-tree indexes on `people(created_at DESC,id DESC)`, `people(expires_at)`, `photos(person_id,created_at,id)`, and `write_receipts(expires_at)`. Primary key and uniqueness constraints already create indexes. Scan the small gallery for name searches. Start without an approximate nearest-neighbor index.

After every commit, each photo must have exactly one template for the current pipeline. Check this invariant at startup, in write transactions, and after migrations. A missing vector or pipeline version mismatch blocks matching and produces a gallery error. The demo uses data covered by consent for all three pilot operations. Before adding multiple galleries, include organization and gallery keys in every relationship, uniqueness constraint, authorization scope, and query.

## Atomic writes and duplicate detection

1. Authenticate the request, enforce the body size limit, and normalize its fields. Compute `request_mac` with HMAC-SHA-256 over length-prefixed fields covering the operation, target ID or name, confirmation, notice version, and each file's bytes in order. Exclude the multipart boundary. Use a dedicated secret key for the installation.
2. Look up an unexpired receipt. Return `RESULT_REMOVED` if it is marked removed or `KEY_REUSED` if the MAC differs. If the MAC matches, return the original IDs and status. If there is no receipt, process the images outside the transaction. Compute a separate `content_mac` over the dimensions and orientation-corrected BGR pixels, with a distinct domain prefix. Re-encoded copies can evade exact duplicate detection.
3. In the write transaction, lock the `gallery` row with `FOR UPDATE` and check the receipt again before duplicate checks. Reread the person's expiry, photo count, count of active people, and pipeline version. Handle expired records before checking for duplicates. If a MAC repeats within the batch or already exists in the gallery, reject the entire batch. Keep the identity associated with an existing duplicate private.
4. Create the person if needed, insert every photo and template, record a receipt valid for 24 hours, and commit. Roll back the entire batch on error. Run inference before taking the lock. If a person already has four photos, concurrent additions can commit only one more photo in total.
5. To delete a photo or person, lock the gallery row, mark all related receipts as removed and clear their contents, then delete dependent data in the same transaction. A replay within the receipt's validity period returns the removed status and leaves the deletion in effect.

## Search on MPS and CUDA

Search and Identify use the gallery's template matrix on the GPU. Read eligible IDs, expiry times, vectors, and the gallery revision in one snapshot. For 1,000 people, keep an FP32 tensor of up to `[1000,5,512]` and a mask of valid templates. Order people and photos by ascending UUID for deterministic ties. Batch all usable frames in `Q @ E.T` against the template matrix. Mask empty or expired entries with `-inf` before taking the maximum per person. Use a stable sort for the person ranking so equal scores follow the UUID order. Verify loads templates by person ID and scores them on the GPU.

Before each attempt, compare PostgreSQL's revision with the GPU cache. If it has changed, rebuild the matrix from the eligible gallery and replace the matrix and ID mapping together. Invalidate the old copy immediately after a deletion or consent withdrawal. Check expiry against the database clock on every attempt, even if the revision is unchanged. Before returning a result, recheck the revision and eligibility in a fresh snapshot. If a concurrent write or expiry changes the set of eligible candidates, discard the result and return `409 GALLERY_CHANGED`. Matching stops if the database loses connectivity. The GPU copy remains subject to database authorization and deletion checks. Measure reload costs on both GPU backends. The pilot uses one worker and one gallery.

## Reference queries

Use this SQL offline to verify GPU results. A GPU failure stops runtime matching. The query aggregates scores for **one frame** and uses bind parameters. Run all frames in one short, read-only [REPEATABLE READ](https://www.postgresql.org/docs/current/transaction-iso.html) transaction with a shared timestamp and `pipeline_id`. Begin the transaction after inference. Schema creation is handled by migrations.

```sql
WITH per_photo AS (
    SELECT p.id AS person_id, f.id AS photo_id,
           1 - (t.embedding <=> $1::vector(512)) AS score
    FROM people AS p
    JOIN photos AS f ON f.person_id = p.id
    JOIN templates AS t ON t.photo_id = f.id
    WHERE p.expires_at > transaction_timestamp()
      AND t.pipeline_id = $2
),
per_person AS (
    SELECT DISTINCT ON (person_id) person_id, photo_id, score
    FROM per_photo
    ORDER BY person_id, score DESC, photo_id
)
SELECT person_id, photo_id, score
FROM per_person
ORDER BY score DESC, person_id;
```

- **Identify** can add `LIMIT 2` to the outer query to get two distinct people per frame. Apply the [pipeline's consensus rule](pipeline.md) after the query.
- **Search** retains every person until it computes their lowest score across usable frames. It then applies the threshold, sorts, and returns up to three people. Taking the top three per frame can discard the person with the strongest scores across frames.
- **Verify** uses a separate query that filters by `p.id = $3` from the start, checks expiry, and fetches only that person's templates for direct scoring. Return 404 if the person is missing. Verification stays scoped to that person.
- Queries issued after a deletion commits must see the updated gallery. For a request already in progress, use a fresh snapshot to check that the winning person and photo are still eligible before responding. If a relevant change occurred, discard the result and request a new capture. The UI discards late results after a gallery change.

## Scaling beyond the pilot

[HNSW](https://arxiv.org/abs/1603.09320) can miss a close competitor and inflate the gap between the first and second people. With at most five templates per person, the six **exact nearest photos** include at least two distinct people whenever the gallery has at least two. Approximate retrieval can miss the true runner-up despite returning six photos. Measure recall for the two highest-scoring people and the share of decisions that change, alongside vector recall.

If Elasticsearch is added, PostgreSQL remains the source of truth. Write change events in the same transaction, synchronize by ID and version, apply deletions before serving stale search results, and reconcile the index periodically. Apply eligibility filters before kNN, retrieve extra candidates, and rescore them from the eligible database records. With [plain cosine similarity on `dense_vector`](https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/dense-vector), `_score=(1+cosine)/2`. Apply cosine thresholds to exact cosine scores after rescoring, since Elasticsearch scores may be rescaled, boosted, or quantized. [Vector search analysis and experiments](research/vector-search.md).

## Data protection and retention

- Use an encrypted local volume and a private database network. Give the runtime account no DDL privileges. Disable automatic backups for the disposable pilot gallery. Keep portraits and embeddings out of external AI services. Both are sensitive. A compromised database account can still read data on an encrypted volume.
- The proposed retention period is 30 days from profile creation. Adding photos leaves the original expiry date in place. Display the retention period before saving and exclude people from queries as soon as they expire. Run cleanup at startup, hourly in the backend, and before writes as needed. Delete records proactively when consent is withdrawn. Monitor overdue records and cleanup failures. Data excluded from queries may still exist in WAL or copies. Define copy retention before production use.
- Discard query images, identity-linked results, query vectors, EXIF, and original filenames. Measure attempt counts by mode, error categories, latency, queueing, and versions. Keep bodies, name searches, URLs containing real IDs, and SQL parameters out of logs. [OWASP Logging](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html).
- Changing the encoder or alignment can make vectors incompatible even at the same dimensionality. Small stored JPEGs may lack the information a new pipeline needs to recreate templates. For the pilot, create a new gallery and enroll people again with consent. A production migration needs parallel template creation, coverage checks, recalibration, a version-wide cutover, and a time-limited rollback path. Apply deletions to both galleries.
