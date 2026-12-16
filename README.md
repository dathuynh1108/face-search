# Face Search

**Webcam search, open-set identification and one-to-one verification on Apple MPS or NVIDIA CUDA.**

[Run locally](docs/running-cuda.md) · [Technical report](docs/pipeline.pdf) · [Benchmarks](#what-the-benchmarks-show) · [Configuration](#configure-the-pipeline) · [Research guide](docs/research/README.md)

Face Search compares a webcam capture with a PostgreSQL gallery. An operator can add one to five photos per person, inspect live face boxes, review candidates and remove profiles. The same pipeline supports three different questions.

| Mode | Question | What the operator sees |
| --- | --- | --- |
| **Search** · 1:N | Who looks similar? | Up to three distinct people, ranked for review |
| **Identify** · 1:N | Is this person in the gallery? | A suggested name, an unknown result or a request to retry |
| **Verify** · 1:1 | Does the face match the claimed profile? | A comparison with that profile alone |

> [!IMPORTANT]
> This is a supervised research system. A face match alone cannot establish liveness, authorize entry or prove control of an identity document. Review [checkpoint terms](docs/checkpoints.md) and [commercial readiness](docs/commercial-readiness.md) before using any model outside research.

## Architecture

![React sends enrollment photos and webcam frames to FastAPI, which uses a bounded GPU worker and PostgreSQL with pgvector.](docs/figures/architecture.svg)

The [React client](ui/README.md) sends a single JPEG per live WebSocket request or three JPEGs for a manual comparison. [FastAPI](backend/README.md) owns the gallery and GPU worker. PostgreSQL stores aligned enrollment crops and 512-dimensional vectors with pgvector. The worker compares unit vectors by exact cosine similarity on the GPU. The pilot supports up to 1,000 people and five photos each.

## What the benchmarks show

### NVIDIA GeForce RTX 4090 · CUDA 12.8 · FP32

| Processing time, p50 / p95 | ArcFace iResNet-100 | LVFace-B |
| --- | ---: | ---: |
| Live frame through a cached seven-person decision | 25.84 / 26.90 ms | 23.44 / 26.44 ms |
| One photo through enrollment preprocessing | 29.73 / 34.95 ms | 26.80 / 29.17 ms |
| Three images through embedding | 39.19 / 39.77 ms | 38.37 / 48.48 ms |

The [capture benchmark](docs/capture.md) includes detection, OpenCV alignment, quality checks, head pose and two encoder views. Each path uses 20 warm-ups and 100 synchronized calls. The live replay uses a repeated JPEG and an established track. Camera sampling, browser rendering, network and database latency are outside these measurements.

### Recognition quality on the RTX 4090

On [LFW with ten BLUFR splits](docs/lfw-1n.md), the two models rank the right person first almost equally often. Which one returns more correct names changes with the number of false identifications the evaluation allows. Native low-resolution crops from [QMUL](docs/qmul.md) expose a different problem. Most genuine pairs fail at a strict false accept rate.

| Test | Measure | ArcFace iResNet-100 | LVFace-B |
| --- | --- | ---: | ---: |
| LFW / BLUFR · 1,000 people | Rank 1 before rejection | **99.836%** | 99.811% |
| LFW / BLUFR | Rank-1 DIR at FPIR ≤ 1% | 99.657% | **99.780%** |
| LFW / BLUFR | Rank-1 DIR at FPIR ≤ 0.3% | **99.425%** | 97.540% |
| SurvFace · 10,640 pairs | Ten-fold accuracy | 62.857% | **70.122%** |
| SurvFace · 5 false accepts in 5,320 pairs | True accept rate | 2.293% | **6.053%** |
| SurvFace · 3,000 identities | Rank 1 before rejection | 4.768% | **12.287%** |
| SurvFace · 182,159 probes | Rank-1 TPIR near 0.3% FPIR | 0.0116% | **0.1655%** |
| TinyFace · 157,871 gallery images | Rank 1, all 3,728 queries | 24.517% | **42.436%** |
| TinyFace · 149 gallery copies removed from queries | Rank 1, 3,579 queries | 21.375% | **40.039%** |

Rank-1 DIR and TPIR count enrolled searches that return the correct name. FPIR counts searches by outsiders that return any name. The BLUFR rates average ten splits with repeated images and split-specific cutoffs. The verification folds use thresholds selected on the other nine folds. These RTX 4090 runs use two views per crop and skip webcam capture gates. BLUFR includes landmark alignment. SurvFace and TinyFace use the supplied crops without a new landmark fit. They do not establish a production error rate.

### How reliable is the threshold?

In a separate seven-person experiment, changing the LVFace-B cutoff from 0.450 to 0.379 yielded one additional correct result among 101 usable known searches. Only 101 of 318 attempted searches passed capture checks. Zero false names in 442 usable outside searches leaves a one-sided 95% upper bound of 0.676% under independence. The trial cannot establish a 0.3% limit. In the [three-image test with the actual capture rules](docs/capture.md), changing that cutoff recovered no additional names. [Calibration evidence and sample sizes](docs/calibration-evidence.md) · [Aggregate results](docs/results/)

## From a camera frame to a decision

![Face detection, alignment, quality checks, optional pose estimation on the original head crop and the four output paths.](docs/figures/pipeline.svg)

1. **Detect and align.** [RetinaFace](https://arxiv.org/abs/1905.00641) predicts a box and five landmarks for each face. The reference protocols fit a similarity transform and call OpenCV’s `warpAffine` to obtain a 112 × 112 RGB crop.
2. **Check the capture.** Roll comes from the eye line. After brightness and blur checks, optional [6DRepNet](https://github.com/thohemp/6DRepNet) estimates yaw and pitch from a separate, unaligned head crop. The dashed arrows show this optional check.
3. **Encode and compare.** In flip mode the encoder adds the raw descriptors of the original and its horizontal reflection, then normalizes once. Each reference keeps its own vector. Each person receives their best photo score in each frame.
4. **Decide.** Live identification waits for three consecutive usable observations of a track, a consistent winner and sufficient separation from the next person. The UI draws the newest box. Manual comparison needs at least two usable frames out of three. Verify never searches other identities.

[Decision equations](docs/pipeline.md) · [Live tracking](docs/ui.md#live-camera-overlays) · [Storage and retention](docs/storage.md) · [API contract](docs/api.md)

### Model internals

![RetinaFace feature pyramid and heads, followed by iResNet-100 or the 24-block LVFace-B transformer.](docs/figures/models.svg)

[ArcFace](https://arxiv.org/abs/1801.07698) describes the training loss. The CNN backbone here is iResNet-100. [LVFace-B](https://arxiv.org/abs/2501.13420) uses a vision transformer trained on Glint360K. Both produce 512 numbers, but the coordinates differ. Always rebuild the gallery when changing encoder or embedding protocol. [Preprocessing and migration](docs/recognition-protocols.md) · [Recent research and competing methods](docs/research/frontier.md)

## Run locally

Use Python 3.12 with uv, Node.js with npm, and PostgreSQL 16 with pgvector. Inference requires a supported GPU. Model setup is explicit and verifies file hashes.

1. Follow the [setup guide](docs/running-cuda.md#configure-secrets-and-artifacts) to create secrets, prepare the model bundle and initialize a fresh database.
2. Start the backend using [native MPS](docs/running-cuda.md#use-the-database-with-native-mps) or [Docker Compose with NVIDIA CUDA](docs/running-cuda.md#initialize-postgresql-and-start-cuda). Check `http://127.0.0.1:8100/health/ready`.
3. Run `cd ui && npm ci && npm run dev`. Open [localhost:5173](http://localhost:5173) and sign in with the local `FACE_TOKEN`. Choose **Add photos** to enroll a consenting participant. Start **Identify** with the webcam.

The browser sends frames to the local backend while live identification is on. Video and query frames are discarded. Enrolled profiles expire after 30 days. Use **Single capture** to send images only on request.

## Configure the pipeline

| File | What it controls |
| --- | --- |
| [Default pipeline](backend/config/pipeline.json) | ArcFace legacy mode, face detection, capture quality, pose limits and tracking |
| [LVFace-B flip pipeline](backend/config/lvface-b-flip-pose.json) | ViT, flip fusion, 6DRepNet and the capture rules |
| [Example MPS policy](backend/config/lvface-b-flip-pose.mps.experimental.json) | Per-mode threshold `tau`, inter-frame similarity `rho`, Identify margin `delta` and one-person cutoff `tau_single` |

For the LVFace-B example, run this from the repository root in a clean shell. This prints the selected configuration’s identifiers. Use the same selection when preparing and serving the matching [model bundle and gallery](docs/recognition-protocols.md).

```sh
cd backend
export FACE_PIPELINE_CONFIG=config/lvface-b-flip-pose.json
export FACE_POLICY=config/lvface-b-flip-pose.mps.experimental.json
uv run --locked python -m face_search.calibration provenance
```

The example sets Identify to `tau = 0.45`, `delta = 0.08` and `rho = 0.40`. A change to the capture gates invalidates the previous policy. Restart after changes. Keep credentials outside these files. [Configuration, calibration and compatibility](backend/POLICY.md)

## Reproduce or contribute

- Reproduce the [LFW / BLUFR](docs/lfw-1n.md) and [SurvFace / TinyFace](docs/qmul.md) protocols. Report the archive checksum, split, checkpoint, input preprocessing, device, error counts and achieved operating point.
- For camera work, include failed captures, independent visits, look-alikes and people outside the gallery. See the [evaluation plan](docs/validation.md) and [hosting plan](docs/hosting.md).
- Share aggregate measurements and reproducible code. Keep photos, videos, embeddings, secrets and weights out of issues and patches. Preserve [third-party notices](backend/NOTICE-networks.md).

[Specification](docs/README.md) · [LaTeX source](docs/pipeline.tex) · [Latency measurements](docs/benchmarks.md) · [Research by use case](docs/research/README.md)
