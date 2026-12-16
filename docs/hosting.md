# From local pilot to hosted service

**Proposal.** Start with a private, supervised deployment for one site, one gallery and one active camera. Keep FastAPI and inference in one process per GPU. A single GPU outage will interrupt capture. Provide a manual alternative and agree on acceptable downtime and data loss before onboarding a site. This plan assumes no automatic access or eKYC decision.

The [Compose setup](../compose.yaml) binds the API and PostgreSQL to loopback. The [local API](../backend/face_search/main.py) checks the host as well as the origin and uses a shared operator secret. Changing `FACE_ORIGINS` alone cannot enable hosting. Keep local mode explicit and isolated from hosted authentication.

## Refactor in order

| Priority | Change | Regression check |
| --- | --- | --- |
| 1. Separate transport and permissions | Keep HTTP parsing, WebSocket framing and error mapping at the boundary. Resolve the operator and authorized gallery once per request. Route profile lists, details and portraits through the same application authorization checks as writes and comparisons. | Preserve the local [API contract](api.md), error redaction, consent checks and [socket tests](../backend/tests/test_api.py). Reject unauthorized reads before calling the store. |
| 2. Preserve worker boundaries | Keep admission, thread ownership, deadlines and shutdown together in the [GPU worker](../backend/face_search/worker.py). Pass a disconnect callback from the route so application code no longer needs a FastAPI request. Keep enrollment, manual matching and live tracking as distinct operations in the [application](../backend/face_search/service.py). | Stall a worker, time out its caller and submit another job. The second job must wait until the first actually exits. Exercise cancellation while waiting and confirm capacity recovers. |
| 3. Keep transactions intact | Keep the gallery lock, receipt recheck, limits, inserts and revision increment in one [store transaction](../backend/face_search/store.py). Keep inference outside the lock. Bound database connections, lock waits and statement times within request deadlines. | Run [concurrent write, expiry and rollback tests](../backend/tests/test_store.py). Inject a slow database and check that probes and unrelated requests recover. |

Preserve exact [GPU scoring](../backend/face_search/matching.py). At the current ceiling of 1,000 people × 5 photos × 512 FP32 values, the embedding matrix uses about 9.8 MiB before masks, model weights and working memory. Measure inference, database round trips and cache reloads before introducing another index or service.

## Private pilot architecture

```text
Operator browser
    │ HTTPS and WSS, one origin
    ▼
TLS proxy ── static UI
    │ private API and WebSocket upstream
    ▼
FastAPI process ── operator sessions and access checks
    ├── bounded worker ── CUDA inference and exact scoring
    └── private PostgreSQL 16 + pgvector
```

Serve a built UI. Allow only the proxy to reach the API. Validate the configured public host and exact browser origin, strip untrusted forwarding headers and trust only the configured proxy. Keep health probes private. Disable body spooling, API caching and raw URL logging at every hop. Use encrypted storage and authenticated, encrypted connections across hosts. Mount verified models and policy files read-only. Apply [schema migrations](../backend/migrations/001_gallery.sql) separately from the [runtime role](../backend/migrations/002_runtime.psql).

**Operator access.** Use an identity provider and short-lived, revocable server sessions with Secure, HttpOnly and SameSite cookies. Protect state-changing HTTP requests against CSRF. Check the session and origin before accepting a socket, then require explicit consent and authorize its mode before accepting frames. Close on expiry, logout or revocation. Remove the shared token from the hosted client and update the handshake and client together. Never place credentials in URLs.

Grant profile and portrait reads, enrollment, deletion, Search, Identify and Verify separately. The [live overlay](../backend/face_search/live.py) uses Identify even in Search mode, so require Identify permission for names or suppress them. Keep Verify preview detection-only. Bind a verification claim to an authorized profile server-side. Reject arbitrary profile IDs outside that scope.

**Isolation.** The [schema](../backend/migrations/001_gallery.sql) has a single gallery row, global duplicate detection and receipt keys. The matcher holds one gallery cache. Give each initial site a dedicated deployment, database, runtime credentials and MAC key. Bind the site to the authenticated session and deployment. Test with two isolated sites. A session at site A must never retrieve site B’s profiles, portraits, socket results or cached candidates. A cursor from A must fail at B. An identical upload or receipt key at B must reveal nothing about A.

Before sharing a database, scope every relationship, uniqueness constraint, query, lock, revision and cache by tenant and gallery, then test with identical IDs in both galleries.

## Transport and overload

Mirror the [upload limits](../backend/face_search/uploads.py) and [server socket settings](../backend/Dockerfile) at the edge. Apply per-operator request and connection limits before allocating worker capacity.

| Path | Current input and timing |
| --- | --- |
| Inspect / enroll | One photo for inspection or 1–5 for enrollment, up to 5 MiB each. Body caps are 6 and 26 MiB respectively. |
| Manual comparison | Three JPEGs up to 1 MiB each, 4 MiB total body cap. |
| Live | One JPEG up to 1 MiB per message. Server queue depth one, 5 seconds per receive. Wait for the result before sending the next frame. Drop stale frames. |

HTTP body parsing has a 15-second budget. After parsing, queueing and execution share 12 seconds for writes or 4 seconds otherwise. Set proxy deadlines to allow these budgets plus transport overhead. Two slots cover uploads and live frames, including multipart parsing. The worker executes one job at a time. A timed-out job still occupies a slot until it finishes.

Respect `429 BUSY` and `Retry-After`. Retry an uncertain write with the same UUIDv4 `Idempotency-Key` and identical fields and ordered files within the 24-hour receipt window. On `GALLERY_CHANGED`, discard the result and capture again.

If measured queue delays justify a separate GPU service, keep authorization, receipts and final revision checks in the API. Use a private authenticated binary RPC with size limits, a propagated deadline and an explicit pipeline ID. Keep live state on one worker per connection. Terminate and restart capture on worker loss. Avoid persistent queues for frames.

## Release gates

### 1. Stage with synthetic fixtures

Follow the [backend checks](../backend/README.md) using a disposable database and the target CUDA bundle. Run `uv run --locked python -m pytest -q -rs` from `backend/`. Confirm the database suite and trained round trip ran. Repeat the HTTP and socket flows through the proxy. Add these fault tests before opening a site.

| Trigger | Required outcome |
| --- | --- |
| Session revoked during capture | Stop the stream and withhold pending results. |
| Delete a matched profile during inference | Reject the stale result. A new capture excludes the deleted profile. |
| Lose the reply after commit | Within 24 hours, a replay returns the original IDs and the gallery contains only one committed batch. After deletion, replay returns `RESULT_REMOVED`. |
| Disconnect PostgreSQL or fail GPU inference | Return an unavailable error and suppress identity output. Confirm recovery after restoring storage or restarting the worker. |

### 2. Qualify each mode

`/health/ready` checks storage and loaded vision. [Policy status](../backend/face_search/calibration.py) checks population size, while the decision also checks photo counts. Exercise the intended populations and sample counts, wrong runtime and absent policy. Confirm unavailable modes disclose no identity. Before operational use, review [checkpoint permissions](checkpoints.md), evaluate [held-out error rates](validation.md) on the target setup and approve each calibrated policy. Experimental thresholds stay confined to supervised research.

### 3. Open one site

Measure cold and warm p95/p99 latency by stage, frame gaps, busy responses, timeouts, GPU memory, database waits and cleanup failures. [Tracking](../backend/face_search/live.py) resets after a gap over 0.8 seconds. Test this over the actual network during an enrollment and again at full gallery size. Stop expansion if tracks repeatedly reset or deadlines expire. Alert on readiness loss and overdue deletion.

Restrict audit records to operator, site, action, time, request ID and outcome. Exclude names, images, vectors, scores, tokens, SQL parameters and query strings.

## Rollback and recovery

- **Application release.** Drain sockets and in-flight writes. Restore the previous image, model manifest and policy together against a compatible schema. Run the synthetic smoke test in isolation before reopening traffic.
- **Pipeline change.** Pause writes and cleanup. Dry-run [re-embedding](../backend/face_search/reembed.py) against a fresh gallery with the same MAC key. For a compatible migration, apply the copy and verify profile, template and receipt parity before switching. Re-enroll if the original crops are unsuitable. Test rollback while writes remain frozen. After writes resume, reconcile additions, deletions, expiries and receipts before any switch back. Never serve a stale copy.
- **Database restore.** [Profiles expire](storage.md) 30 days after creation. Cleanup runs at startup and hourly. Keep disposable test galleries out of backups. Before retaining operational backups, define retention for backups and WAL, maintain a separate deletion record with restricted access, and rehearse isolated restore. Reapply withdrawals and expiry before enabling traffic. Verify removed portraits, templates and replay results stay unavailable.
