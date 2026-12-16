# HTTP API contract v1

The backend exports the [OpenAPI document](../backend/openapi.json) from its route definitions and response schemas. The UI uses [generated TypeScript types](../ui/src/generated.ts). See [schema regeneration](../backend/README.md#checks).

## Conventions

- The API prefix is `/api/v1`. Both health endpoints are outside this prefix. Use the UI proxy to keep requests on the same origin and bind to loopback only. Validate the Host and browser Origin against allowlists and keep CORS restricted.
- All data endpoints require `Authorization: Bearer <local token>`. Generate a random token for each installation and configure it as a backend secret. The operator enters it manually in the UI, which holds it in memory. Keep it out of the bundle, URLs, localStorage, logs, and screenshots of logs. This setup is for one operator on the test machine.
- Use UUIDs for IDs, RFC 3339 UTC timestamps, and UTF‑8. JSON fields use snake_case. Send `Cache-Control: no-store` for data, error, and image responses. Every response carries a server-issued `X-Request-Id`. Reject unknown fields and repeated singleton fields. Fields are required unless marked optional. Keep embeddings on the server.
- Requests with images use `multipart/form-data`. Send image lists as repeated parts with the same field name, in selection order. Reject URLs, file paths, and base64 strings. Check the file signature and decoder result, ignore the filename, and reject animated images. The backend admits up to two multipart requests before parsing and sends one job at a time to the GPU. [OWASP File Upload Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html).
- Enrollment images must be JPEG or PNG. Each file is limited to 5 MiB, 12 megapixels, and 6,000 px on the longer side. A batch may contain up to 5 images totaling 25 MiB of image data. Webcam requests contain exactly 3 JPEGs, each at most 1 MiB and 1280 px on the longer side. The corresponding request body limits are 6 MiB for inspection, 26 MiB for saving, and 4 MiB for search, including multipart overhead.
- The multipart reader counts streamed bytes and keeps its in-memory limit above the maximum permitted body. The worker allows 15 seconds for upload parsing, then 4 seconds for inspection or a webcam decision and 12 seconds for a write. Disable request body logging at the proxy, in APM and in access logs.

## Live camera WebSocket

Connect to `/api/v1/live` through the same-origin UI proxy. The handshake checks Host and Origin and rejects query parameters. Send a JSON object with `token` (the operator code), `consent_confirmed` (boolean true) and `mode` (`identify`, `search` or `verify`). The server replies with `{"ready":true}`. Keep secrets out of URLs and logs. After authentication, send one binary JPEG per message, at most 1 MiB and 1280 px on the longer side. Wait for the reply before sampling the next frame. The browser caps the rate at ten samples per second. A five-second idle timeout closes the socket.

The [LiveFrame schema](../backend/face_search/contracts.py) returns `faces` with a connection-local track number, a normalized `[x,y,width,height]` box in unmirrored source coordinates and a status. Only `match` includes a candidate. Possible states are `checking`, `match`, `unknown`, `quality`, `empty`, `unavailable` and `detected`. The last state is the detection-only Verify preview. The client presents live suggestions for review. It never uses them as verification decisions.

For Search and Identify the worker associates detections from adjacent samples when the overlap is unambiguous in both directions and IoU is at least 0.25. A missing track, competing association, quality failure, gallery revision or gap over 800 ms resets the evidence. At most two prior embeddings per track remain in memory between messages. The third usable frame triggers the existing Identify thresholds, cross-frame consistency and distinct-person margin checks. The next update recomputes the decision. Interrupting the socket discards session history. A close after acceptance uses 4000 plus the HTTP error number, with a short error code as the reason.

With the [head pose filter](recognition-protocols.md#head-pose) enabled, a rejected face retains its box and returns `quality` with `EXCESSIVE_YAW` or `EXCESSIVE_PITCH`. The live name always follows Identify limits. The Search button applies a wider range. Verify preview shows boxes only. Actual verification checks pose during capture. Angles and head crops stay private to the worker.

## Endpoints

| Method and path | Input | Success |
| --- | --- | --- |
| `GET /health/live` | Loopback, no authentication | 200 with `{"status":"ok"}` when the process is running |
| `GET /health/ready` | Loopback, no authentication | 200 when the GPU, database, schema, and pipeline are ready for photo management. Otherwise 503. The only field is `status`, with a value of `ready` or `unavailable`. |
| `GET /gallery` | No parameters | 200 with gallery state and mode availability, as shown below |
| `GET /people` | Optional `q`, 1–80 characters. `limit` defaults to 20 and accepts 1–50. Optional `cursor`. | 200 with `{items: PersonSummary[], next_cursor: string or null}` |
| `GET /people/{person_id}` | Person ID | 200 with `PersonDetail` |
| `GET /people/{person_id}/photos/{photo_id}` | Both IDs must refer to the same profile | 200 with a metadata-free 112×112 crop, `image/png` for new reference enrollments or `image/jpeg` for legacy portraits |
| `POST /photos/inspect` | Exactly one `image` file and `consent_confirmed=true` | 200 with `{box: [x,y,w,h]}` on the orientation-corrected image. Each value is in [0,1] with the origin at the top left. The image is discarded. |
| `POST /people` | `display_name`, `photos`, both confirmations, and an idempotency key | 201 with `WriteResult`. Creates the person and photos in one transaction. |
| `POST /people/{person_id}/photos` | `photos`, both confirmations, and an idempotency key | 200 with `WriteResult`. Preserves the profile name and expiration. |
| `DELETE /people/{person_id}/photos/{photo_id}` | Pair of IDs | 204 with no body. Deleting the last photo returns `409 LAST_PHOTO`. |
| `DELETE /people/{person_id}` | Person ID | 204 after deleting all templates and photos for that person |
| `POST /search` | `frames` in capture order and `consent_confirmed=true` | 200 with a ranked candidate list or a retry response |
| `POST /identify` | Same input as Search | 200 with one candidate, an unknown result, an empty-gallery result, or a retry response |
| `POST /verify` | Same input as Search plus `person_id`, the UUID of one profile chosen in advance | 200 with a match decision or a retry response. A UUID with no matching profile returns 404. |

The example below shows `GET /gallery` after decision policies have been configured. For each mode in `modes`, `empty` means the gallery is empty, `unavailable` means the pipeline failed, `uncalibrated` means the policy is missing or outside its validated scope, and `ready` means the mode is available. Report the infrastructure failure first if the gallery cannot be read. `policy_id` and `policy_kind` are null when no policy applies. A ready mode reports `experimental` or `calibrated` in `policy_kind`.

```json
{
  "people_count": 28,
  "photo_count": 63,
  "max_people": 1000,
  "max_photos_per_person": 5,
  "pipeline_id": "retina-r50-arc-ir100-v1",
  "modes": {
    "search": {"state":"ready","policy_kind":"experimental","policy_id":"search-v1"},
    "identify": {"state":"ready","policy_kind":"experimental","policy_id":"office-v1"},
    "verify": {"state":"ready","policy_kind":"experimental","policy_id":"enrollment-v1"}
  }
}
```

`PersonSummary` contains `person_id`, `display_name`, `photo_count`, `cover_photo_id`, `created_at`, and `expires_at`. `PersonDetail` adds `photos`, an array of `{photo_id, created_at}` sorted by timestamp ascending, then by ID ascending to break ties. The UI fetches each image with authentication and creates an object URL.

Name search matches a substring after NFC normalization. Matching ignores case, preserves diacritics, and treats SQL wildcard characters as literal text. The list uses `created_at DESC, person_id DESC`. The opaque cursor contains the last sort-key pair and is bound to the name filter. Changing the filter restarts pagination. An invalid cursor returns 422. The last page has `next_cursor=null`.

## Saving photos

Normalize `display_name` to NFC and trim whitespace. The resulting name must be 1–80 characters long, with control characters excluded. Use the ID to identify the person. Send both confirmations as text parts, `consent_confirmed=true` and `same_person_confirmed=true`. Each request may add 1–5 photos, with a maximum of 5 per person after the write. One invalid file aborts the entire transaction. `WriteResult` returns photo IDs in file order so the UI can fetch the updated profile.

```json
{
  "person_id": "42f2c531-aedb-4a40-8f6a-26d2ec6c069b",
  "added_photo_ids": ["ca3216cc-8c75-4f45-8a09-640b3ff26aea"]
}
```

Both save endpoints require an `Idempotency-Key` header with a new UUID v4 for each operator confirmation. The backend retains the request receipt for 24 hours. If the client loses the response, retrying with the same key and content returns the original HTTP status and response. Reusing the key with different content returns 409. Check the receipt before checking for duplicate images, including when requests arrive concurrently. Generate a new key whenever the batch or target profile changes. [Transactions and deletion](storage.md).

A repeated deletion of an ID that no longer exists returns 404. The UI treats it as already deleted and reloads the list. Canceling a request in the browser can leave the server transaction running.

## Results by mode

All three endpoints take exactly three frames per capture. They return `retry` for capture problems and an HTTP error when they cannot process the request. Only Search and Identify use `empty` when there are no valid profiles. In any mode, a policy error returns `503 NOT_CALIBRATED`. Automatic fallback between modes is disabled.

### Search

`status=results` includes a `candidates` array with 0–3 elements. Each element follows the `candidate` shape in the Identify example. An empty array means no one met the candidate threshold. A Search result carries no verification status. [Pipeline ranking rules](pipeline.md).

```json
{
  "status": "results",
  "candidates": [
    {
      "person_id": "42f2c531-aedb-4a40-8f6a-26d2ec6c069b",
      "display_name": "An",
      "photo_id": "ca3216cc-8c75-4f45-8a09-640b3ff26aea",
      "score": 0.74
    }
  ]
}
```

### Verify

For a valid profile, return `status=face_match` or `status=no_match` with `accepted_frames` set to 2 or 3, counting the frames that passed quality checks. The result omits names, scores, and other IDs. Selecting `person_id` is reserved for the demo operator. A production account verification service must resolve the subject from the workflow session and keep the demo endpoint private. [Product workflows](product.md).

```json
{"status":"face_match","accepted_frames":3}
```

### Identify

The examples use synthetic data. The UI renders the result from `status` and leaves threshold decisions to the backend. For `match`, `accepted_frames` is 2 or 3, `score` is cosine similarity in [-1,1], and `photo_id` refers to the comparison image. Only `match` includes `candidate`.

```json
{
  "status": "match",
  "accepted_frames": 3,
  "candidate": {
    "person_id": "42f2c531-aedb-4a40-8f6a-26d2ec6c069b",
    "display_name": "An",
    "photo_id": "ca3216cc-8c75-4f45-8a09-640b3ff26aea",
    "score": 0.74
  }
}
```

```json
{"status":"unknown"}
```

```json
{"status":"retry","reason":"MULTIPLE_FACES"}
```

```json
{"status":"empty"}
```

`retry.reason` is a pipeline quality code or `UNSTABLE`. A corrupt file, fewer than three frame parts, or a server failure returns an HTTP error. An out-of-gallery result is a normal response. If a relevant profile changes between reading the gallery and returning the response, discard the result and return `409 GALLERY_CHANGED`. [Pipeline quality checks](pipeline.md).

## Errors and retries

```json
{
  "error": {
    "code": "MULTIPLE_FACES",
    "message": "Choose a photo with only one person.",
    "file_index": 1
  },
  "request_id": "20518556-6997-4e09-8c5f-cc35a2031f0b"
}
```

`file_index` is optional and counts file parts from 0 in request order. `request_id` matches the response header. The UI uses stable error codes and keeps internal details out of messages. If a proxy error has no JSON body, handle it by HTTP status.

| HTTP | Codes and handling |
| --- | --- |
| 400, 401, 403 | `BAD_MULTIPART`, `UNAUTHORIZED`, `ORIGIN_DENIED`. Check the request, access token, or origin. |
| 404 | `NOT_FOUND` for a missing person, mismatched person and photo IDs, or a deleted or expired record. |
| 409 | `DUPLICATE_IMAGE`, `PHOTO_LIMIT`, `GALLERY_LIMIT`, `LAST_PHOTO`, `KEY_REUSED`, `RESULT_REMOVED`, `GALLERY_CHANGED`. Reload the profile and correct the batch if needed. |
| 413, 415 | `PAYLOAD_TOO_LARGE`, `UNSUPPORTED_MEDIA`. Reduce the file size or change the format. |
| 422 | `INVALID_INPUT`, `INVALID_IMAGE`, `CONFIRMATION_REQUIRED`, or a quality code during inspection or saving. Correct the affected field or file. |
| 429 | `BUSY`. Respect `Retry-After` in seconds. Wait for the operator to initiate a new webcam capture. |
| 503, 504 | `MODEL_UNAVAILABLE`, `STORE_UNAVAILABLE`, `NOT_CALIBRATED`, or `TIMEOUT`. Handle these as service errors in the UI. |
| 500 | `INTERNAL_ERROR`. Show the request ID for support and keep the stack trace private. |

Read requests can be retried after a transient error. If a save request times out, keep the same key and content until the outcome of the original transaction is known. Wait for that outcome before creating a new batch.
