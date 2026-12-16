# Evaluation and acceptance plan

See the [statistical review](calibration-evidence.md), [camera path](capture.md) and [native low-resolution results](qmul.md) for measured counts and remaining gaps.

The first release answers two questions. Can an operator add and remove reference photos reliably? Can the three matching modes return useful results without guessing who an unfamiliar visitor is? Report software correctness, biometric performance and GPU throughput separately. The [hardware measurements](benchmarks.md) cover synthetic cases and system timing. The [planning probes](gpu.md) cover individual operations.

## 1. Build a test set around actual decisions

- Use consented, independently labeled captures. Record a pseudonymous identity, enrollment session, query session, device, location class, reference source and capture conditions in the controlled evaluation set. Keep images, labels and per-person results outside Git. The demo's no-retention rule for queries stays in effect. Repeated experiments need a separately authorized evaluation corpus.
- Partition by person into development, calibration and held-out evaluation groups. Within each group, take enrollment photos and query clips on different occasions. A known query must have its own person enrolled in that partition. Unknown subjects must be absent from its gallery. Keep near duplicates and all frames of a clip in one partition.
- For Search and Identify, test galleries of 1, 10, 100 and 1,000 people where real data permits. Vary 1, 3, 5 and mixed numbers of photos per person. Synthetic vectors can test capacity and ranking logic. They cannot establish recognition quality for a 1,000-person office.
- For Verify, draw genuine and impostor claims independently of Search results. Include similar-looking pairs with consent. Separate manually enrolled photos, trusted account portraits and validated document portraits. The first pilot tests only the first category.
- Cover glasses, backlighting, motion, image age, varied camera heights, off-axis faces, one or more people, the same person changing pose and a person switching mid-capture. Use independently defined slices where appropriate and permitted. Report missing coverage and the denominator for each slice.

## 2. Fix the operating point before testing

The following are **proposed internal pilot goals**, not performance claims or limits for authorizing access. A production owner must establish acceptable risks for each actual deployment.

| Mode | Metric and denominator | Proposed pilot target |
| --- | --- | --- |
| Search | Recall@3 = known attempts with the right person in the list / all known attempts. Also report the fraction of unknown attempts with a nonempty list. | Recall@3 ≥ 95%, nonempty lists on unknown attempts ≤ 5% |
| Identify | FPIR = unknown attempts assigned any name / all unknown attempts. Rank-1 FNIR = known attempts without the correct name / all known attempts. Report wrong-name assignments separately. | FPIR ≤ 1%, FNIR ≤ 10% |
| Verify | FMR = accepted impostor comparisons / completed impostor comparisons. FNMR = rejected genuine comparisons / completed genuine comparisons. Also report completion and acceptance across entire sessions. | FMR ≤ 0.1%, FNMR ≤ 5% for demo enrollment photos |
| Capture | Count enrollment failures, retries, timeouts and incomplete attempts separately, including failures before scoring. | First-attempt retries ≤ 10% under the stated indoor conditions |

For each mode publish both the end-to-end counts and metrics restricted to scorable comparisons. Do not let a high rejection rate obscure errors. Count one three-frame request as one attempt and record the number of attempts per encounter. Use [NIST 1:N](https://pages.nist.gov/frvt/html/frvt1N.html) and [NIST 1:1](https://pages.nist.gov/frvt/html/frvt11.html) for the distinction between identification and comparison errors.

1. Develop quality gates and the consistency check on development data. Compare the best single frame, the normalized mean and the all-usable-frame rule. Compare max-per-person with a centroid and multiple prototypes at equal error constraints. Keep retrieval exact.
2. On calibration data sweep observed score cutoffs for each mode. Vary the pairwise consistency threshold `rho`, Search cutoff `tau_search`, Identify cutoff `tau` and margin `delta`, and Verify cutoff `tau_verify`. For each mode optimize genuine success subject to its false-positive and retry budgets. Calibrate single-person Identify separately. If no configuration qualifies, report the trade-off and keep the affected mode unavailable.
3. Freeze the capture policy, checkpoint hashes, reference source, gallery and template-count ranges, aggregation, score thresholds, runtime and precision in an immutable policy artifact. A missing policy or out-of-range gallery disables the affected operation. A small supervised experiment can carry a clearly labeled experimental policy, never a production approval.
4. Run held-out data once per frozen candidate. Report counts, point estimates and 95% confidence intervals. For independent errors use a one-sided exact binomial upper bound when checking the risk limit. For repeated subjects use subject-level resampling and report the number of independent subjects. Never treat correlated frames or all pair combinations as independent. For zero errors in n independent trials, the 95% upper bound is `1 - 0.05^(1/n)`. Even with zero errors, a 0.1% upper bound needs 2,995 independent trials. If evidence is insufficient, report **inconclusive**.
5. Evaluate capture integrity and liveness separately before any live identity or access decision. Follow the [PAD evaluation plan](research/liveness.md). A successful face match alone cannot pass that review.

## 3. Correctness tests

| Layer | Required cases and expected behavior |
| --- | --- |
| Image intake | EXIF-rotated JPEG, PNG, grayscale, transparent pixels, malformed files, MIME mismatch, oversized decompressed images, no face and multiple faces. Reject invalid inputs without leaving files behind. |
| Alignment | Compare five-point reprojection and crop pixels with a trusted transform, test asymmetric left/right landmarks, mirrored preview, padding, clipped faces, singular geometry and degenerate vectors. |
| Registration | Create a profile from two photos, append one, reject duplicates within and across requests, race two writes at the five-photo limit, replay the same key and reject a changed payload. One bad photo rolls back the batch. |
| Retrieval | Compare the full GPU score matrix with the [SQL reference](storage.md). Check ties, a single ID, five highest photos belonging to A, B narrowly ahead of C, mixed template counts, missing vectors, expired and just-deleted records. |
| Decisions | Exercise both sides of every threshold and equality. Different top identities, a failed consistency check or any multi-face frame must trigger retry for Identify. Never leak a candidate on unknown. Search returns distinct people. Verify against A must never query B. |
| UI | Test consent before upload, **Add photos** while the camera is off, duplicate names, cancellation, a late camera permission grant, lost camera, tab switch, expired profile, stale response, empty gallery, unavailable modes and retry after a lost write response. Use a virtual camera and a physical webcam. |
| Isolation | Reject missing credentials, unapproved origins and wrong parent/child IDs. Inspect browser cache, multipart temporary storage, proxy logs, traces and SQL logs for prohibited content. Confirm no outbound inference call or automatic weight download. |
| Failure | Force missing GPU, invalid hash, unsupported operator, OOM, a full queue, disconnected DB and revision change during ranking. Return the documented status. Never retry inference on CPU. |

## 4. Performance and rollout

On each GPU run 20 warm-up requests and at least 200 measured attempts per scenario, repeated three times. Record model versions, precision, resolution, actual gallery size, system memory, driver, peak GPU memory and batch size. Time the cold start separately. Break down capture, upload, queue, preprocessing, detection, alignment, encoding, database refresh, ranking and UI rendering. Include cache refreshes after writes. Test concurrency 1, 2 and 4 and report rejected requests. Use [synchronized GPU timing](research/cuda.md).

Initial budgets for one operator are p95 ≤ 2 seconds from click to rendered result, including the 500 ms capture window, p95 ≤ 100 ms for warm gallery scoring and p95 ≤ 5 seconds to save five valid photos. The HTTP timeouts are failure limits. Report p50, p95, p99, throughput and failure counts independently on MPS and CUDA. Check any optimized precision against FP32 at fixed thresholds. Investigate every changed identity or decision.

Roll out to a supervised, consented trial first. Monitor counts, failure reasons, queue depth, expiry cleanup and latency by mode and version. Disable each decision mode independently. If the model or gallery contract changes, roll back the model, policy and corresponding compatible gallery together, honoring all deletions. Stop the trial if an unauthorized identity is returned or data appears in logs. Preserve only approved diagnostic information.
