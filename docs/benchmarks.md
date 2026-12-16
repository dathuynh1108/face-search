# GPU measurements

**[NVIDIA GeForce RTX 4090 · CUDA 12.8 · FP32](capture.md)** covers synchronized live decisions, three-photo batches, per-network timing and the effect of capture gates.

## Original MPS baseline

The [LFW and BLUFR study](lfw-1n.md) compares CNN and ViT identification on public images, with separate calibration and evaluation identities for threshold selection. The [QMUL study](qmul.md) covers low-resolution test crops. See the [calibration review](calibration-evidence.md) for the evidence required to freeze a policy. The timings below apply to the original webcam experiment.

15 December 2026 · [Run the pilot](running-cuda.md) · [Pinned weights](checkpoints.md) · [Evaluation protocol](validation.md) · [LVFace-B comparison](lvface.md#what-we-measured)

The measurements below use the trained RetinaFace ResNet-50 and ArcFace iResNet-100 checkpoints in FP32. All four people in the [16-image fixture](../backend/tests/fixtures/synthetic/) are fictional. Each row has a reference and three query views. Repeated attempts measure system performance. The fixture is too small and too correlated to estimate false matches or missed identifications.

## Synchronized vision pipeline

Each measurement starts with JPEG bytes in memory. It includes host decoding, image transfer, 640×640 detection, five-point alignment, quality checks, 112×112 recognition and L2 normalization. A single enrollment image also produces a portrait and content digest. Each webcam attempt sends three images through the networks in a batch. Timing uses a monotonic clock with GPU synchronization at both ends. HTTP, storage, ranking, the camera capture window and rendering are outside this measurement.

We used 20 warm-ups for each input type, then three runs of 60 single-photo attempts and three runs of 200 three-frame attempts. Tables show nearest-rank percentiles per run in milliseconds. The three numbers in each cell follow run order. Single-photo runs are shorter than the planned acceptance protocol.

| Hardware and input | p50 | p95 | p99 | Attempts/s |
| --- | --- | --- | --- | --- |
| M1 Pro · one photo | 118.4 / 118.5 / 120.1 | 138.0 / 123.7 / 125.5 | 172.4 / 186.9 / 130.1 | 8.27 / 8.35 / 8.28 |
| M1 Pro · three frames | 236.9 / 231.9 / 249.9 | 256.1 / 253.6 / 333.5 | 270.3 / 271.2 / 447.9 | 4.17 / 4.24 / 3.81 |

The Apple M1 Pro had 16 GiB unified memory and ran macOS 27.3 arm64, Python 3.12.0, PyTorch 2.11.0 and torchvision 0.26.0. MPS fallback was disabled. Loading and startup warm-up took 3.02 s after imports. The encoder accepted all 180 reference inputs and 1,800 query frames. [MPS run data](results/vision-mps.json).

The [RTX 4090 study](capture.md) uses the flip protocol, 6DRepNet and LFW inputs. Keep those timings separate from this earlier legacy baseline.

As a separate check, we took the minimum cosine across each row's three queries against each of the four references. On MPS, all four rows ranked their own reference first. The smallest genuine score was 0.660582 and the largest different-row score was 0.265175. These observations do not justify a decision threshold.

## Local HTTP benchmark

The API ran on the M1 Pro with a single Uvicorn worker and PostgreSQL 16.16 with pgvector 1.0.0. The gallery contained three enrolled identities with one photo each. A client reused one loopback HTTP connection per worker and rotated the three clips. The client measured elapsed time from the start of each multipart POST until the HTTP response body arrived. The interval includes request scheduling, inference, gallery access and a decision. It excludes browser capture and rendering. The [raw summaries](results/api-mps.json) include failure counts and separate decision-only percentiles.

| Mode and run | Attempts | p50 ms | p95 ms | p99 ms | Outcomes |
| --- | ---: | ---: | ---: | ---: | --- |
| Identify 1 | 200 | 766.5 | 3105.5 | 4399.3 | 5 HTTP 504, 195 match |
| Identify 2 | 200 | 585.9 | 4359.7 | 4749.9 | 47 HTTP 504, 153 match |
| Identify 3 | 200 | 289.5 | 515.2 | 615.4 | 200 match |
| Identify 4 | 200 | 265.5 | 350.9 | 652.2 | 200 match |
| Identify 5 | 200 | 260.8 | 318.4 | 358.0 | 200 match |
| Search 1 | 200 | 270.7 | 363.1 | 445.8 | 200 results |
| Search 2 | 200 | 269.5 | 287.2 | 385.8 | 200 results |
| Search 3 | 200 | 257.4 | 273.9 | 290.3 | 200 results |
| Verify 1 | 200 | 277.7 | 370.6 | 439.7 | 200 face_match |
| Verify 2 | 200 | 275.6 | 327.6 | 391.1 | 200 face_match |
| Verify 3 | 200 | 265.8 | 298.7 | 364.9 | 200 face_match |

The first two Identify runs overlapped heavy host activity, including browser testing. The server kept the four-second processing deadline. We retained all HTTP 504s in the percentiles. Load dropped before the last three runs. There was no change to the model or deadline. Other activity on the machine was uncontrolled, so the runs cannot establish a causal explanation or a latency guarantee.

With two simultaneous Identify clients, 200 of 200 attempts returned a match. The median was 537.0 ms, p95 was 600.4 ms and throughput was 3.69 completed requests/s. With four closed-loop clients, two requests reached a decision and 198 received HTTP 429. The two decision times were 303.9 and 594.5 ms. The one-active, one-waiting capacity limit applies before image parsing. Rejected calls return immediately, and the benchmark client issues its next call without backoff. Its aggregate request rate under overload would misrepresent recognition capacity.

## Live overlay check

The M1 Pro processed a separate two-person 960×540 virtual camera feed. One fictional profile was enrolled and one was absent. In Find candidates, the first two replies returned two pending boxes. All 33 remaining replies showed one named match and one unknown visitor. The browser received 5.49 updates/s across 35 replies, including a resize from 1487×1058 to 390×844. Labels followed the correct mirrored boxes. This measures overlay updates on one short synthetic clip. It does not measure camera frame rate or population accuracy.

The revised regression suite passed 86 backend tests on macOS with 17 CUDA-specific skips and 12 desktop/mobile browser tests. The real API test used a separate gallery and exercised the automatic label, manual comparisons, enrollment and deletion. A development reload regression was reproduced with a detached stream and a stale Live preview indicator. The same refresh now returns the camera to its off state.

## Browser timing on the Mac

The live test in Chromium used the local Vite proxy, the real MPS backend and four enrolled synthetic profiles. The fourth was created through **Add photos**. The virtual webcam looped three different views at 640×480 and 12 fps. Each click captured three JPEGs about 250 ms apart. The timer began at the click event and ended one animation frame after the expected decision text first appeared. This includes the capture window and UI update. Camera startup, photo loading after the decision and human review are outside the interval.

| Mode | Timed clicks | p50 ms | p95 ms | Maximum ms |
| --- | ---: | ---: | ---: | ---: |
| Identify | 20 | 914 | 932 | 949 |
| Search | 20 | 914 | 948 | 1,031 |
| Verify | 20 | 914 | 948 | 948 |

Run `npm run test:live -- --timing` using the [UI test setup](../ui/README.md). Each mode performs a functional check and two warm-ups before measuring. The initial harness waited for a Playwright locator before stopping the clock. Its 1,298 ms median in every mode included polling overhead. We replaced that timing method with browser frame sampling and reran all modes. The table reports the corrected measurement. A physical camera and independent sessions are still required for acceptance.

## Functional checks

- The real browser test used a virtual Y4M camera. It enrolled a profile using **Add photos**, identified it, found it in Search, verified it against the selected account, deleted it and confirmed HTTP 404. The physical webcam was left off.
- All three enrolled query rows ranked their reference first in Search. The separate fourth row produced no Search candidates. Its frame leaders differed, so Identify returned `retry` with `UNSTABLE`. Against a one-person gallery the same visitor returned `unknown`. A mixed-identity clip also prompted a retry. Verify returned `face_match` for the three matching claims and `no_match` for the nine other claims.
- On macOS, 78 backend tests passed. All 17 skips required CUDA. These tests include an exact comparison with a pgvector SQL ranking across three queries and nine templates, a 5,000-template numerical check, and a trained GPU and database integration test. Starlette emitted one test-client deprecation warning. Eight desktop and mobile Chromium cases passed against API fixtures. A separate disposable PostgreSQL instance passed both migrations and checked the limited runtime role.
- The Compose configuration passed `docker compose --profile cuda config --quiet`. The Docker daemon was offline on this Mac. The complete Compose image build and NVIDIA service startup still require a Linux NVIDIA host.
- The system still needs an authorized, subject-disjoint evaluation on separate enrollment and camera sessions. Physical camera timing, full profiler traces, presentation attack resistance and employee error rates remain unmeasured.

## Reproduce

First follow [setup](running-cuda.md). The vision command needs the local checkpoints, but no running API. Use `--device cuda:0` on NVIDIA.

```sh
cd backend
PYTORCH_ENABLE_MPS_FALLBACK=0 uv run --locked python -m face_search.benchmark_vision \
  --device mps --models ../.local/models --fixtures tests/fixtures/synthetic \
  --warmup 20 --registration-attempts 60 --webcam-attempts 200 --repetitions 3
```

For HTTP timing, start with an empty test gallery. Use **Add photos** three times to create separate profiles from `photo-00.jpg`, `photo-04.jpg` and `photo-08.jpg`. Keep the rest for queries. Set `FACE_TOKEN` in the client shell without placing it in the command line. Run the following from `backend/`.

```sh
uv run --locked python -m face_search.benchmark --mode identify \
  --fixtures tests/fixtures/synthetic/identify.json --confirm-consent \
  --requests 200 --warmup 20 --concurrency 1
```

Repeat with `--mode search` or change concurrency to 2 or 4. For Verify, copy the fixture directory into an ignored folder under `.local/`. Add the corresponding profile UUID as `person_id` to each manifest row in enrollment order. Select that manifest and `--mode verify`. The [browser test](../ui/README.md) uses the fourth identity and cleans up its temporary enrollment.
