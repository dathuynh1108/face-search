# Face Search implementation specification

[Run the pilot](running-cuda.md) · [Model provenance](checkpoints.md) · [RTX 4090 measurements](capture.md) · [MPS and HTTP timings](benchmarks.md) · [1:N identification and thresholds](lfw-1n.md)

[Technical report (PDF)](pipeline.pdf) · [Single-file LaTeX source](pipeline.tex) · [Product scenarios](product.md) · [Research by use case](research/README.md)

## Experiments and operations

| Decision | Evidence |
| --- | --- |
| Which encoder should we test? | [Recent papers and direct comparisons](research/frontier.md), [low-resolution results](qmul.md) |
| How reliable is a cutoff? | [Held-out counts and uncertainty](calibration-evidence.md), [capture settings and policy files](../backend/POLICY.md) |
| What would hosting require? | [Architecture and rollout](hosting.md), [commercial use and public release](commercial-readiness.md) |

## What the demo should do

An operator clicks **Add photos**, enrolls A and searches using a fresh webcam capture. The operator can inspect a shortlist with Search, ask Identify for one suggestion or select A before running Verify. If B is outside the gallery, Identify can return unknown. Verifying B against A must never reveal who B might be. After enrollment, B should be searchable immediately. Deleting B removes that profile from subsequent requests.

## Pipeline by step

| Step | Selected method | Output and alternatives to evaluate |
| --- | --- | --- |
| 1. Capture | React, browser MediaDevices API, **Add photos** | [Live camera overlays](ui.md#live-camera-overlays), three-frame manual capture or 1–5 enrollment images. [Video sampling](research/video.md) |
| 2. Face detection | RetinaFace ResNet-50, PyTorch FP32 at 640×640 | Boxes, scores and five landmarks. Compare [SCRFD KPS and YOLO face detectors](research/detection-alignment.md). |
| 3. Geometry | Check detection score, face size, eye separation and roll from the eye line | Reject invalid landmarks or absolute roll above 20° before alignment. |
| 4. Alignment and image quality | Fit the five landmarks and sample the [aligned face](pipeline.md). Check brightness and blur. | Keep the 112×112 RGB face for the identity encoder. |
| 5. Head pose (optional) | Run 6DRepNet on a separate 224×224 unaligned head crop from the original image | Check [yaw and pitch limits](recognition-protocols.md#head-pose) for the operation. A failure skips encoding for this face. |
| 6. Recognition and embedding | Encode the aligned face with ArcFace iResNet-100 or LVFace-B. Fuse views when enabled and L2-normalize. | One 512-dimensional FP32 unit vector per accepted face. [Encoder protocols](recognition-protocols.md) |
| 7. Storage | PostgreSQL and pgvector | Store the enrolled crop and vector(512) with its [profile and version](storage.md). Discard queries. |
| 8. Retrieval | Exact batched cosine on the GPU, grouped by person | Search and Identify use the eligible gallery. Verify loads one claimed ID. [ANN alternatives](research/vector-search.md) |
| 9. Decision | Mode-specific thresholds and rejection rules | Search returns a list. [Identify](research/open-set.md) and [Verify](research/verification.md) use separate decisions and evaluation protocols. |

A real office or remote identity workflow also needs [capture integrity and presentation attack detection](research/liveness.md). The three JPEGs in the supervised demo do not establish liveness.

## Architecture

```mermaid
---
config:
  theme: neutral
  flowchart:
    rankSpacing: 26
    nodeSpacing: 28
    padding: 10
    wrappingWidth: 185
---
flowchart TD
    A["React · Add photos"] --> E["FastAPI · Consent check"]
    D["React · Webcam"] --> E
    E --> F["1. RetinaFace R50<br/>Box and five landmarks"]
    F --> G["2. Geometry<br/>Score, size and roll"]
    G --> A1["3. Alignment<br/>112×112 RGB face"]
    A1 --> Q["4. Image quality<br/>Brightness and blur"]
    F -->|Original image and box| P["Unaligned head crop<br/>224×224 RGB"]
    Q -. Pass .-> P
    P --> Y["5. Optional 6DRepNet<br/>Yaw and pitch limits"]
    Y -. Fail .-> R["Skip this face<br/>Show pose guidance"]
    Y -. Pass .-> H["6. CNN or ViT<br/>512-D unit vector"]
    Q -->|Aligned face| H
    H --> I["Enroll"]
    H --> J["Search or Identify"]
    H --> K["Verify claimed ID"]
    I --> L[("PostgreSQL + pgvector")]
    L -->|Gallery| J
    L -->|Claimed ID| K
```

Solid arrows carry data. Dashed arrows show when the optional head pose check runs and whether recognition can proceed. The worker prepares the 224×224 head crop only after the aligned face passes brightness and blur checks. With pose filtering off, accepted aligned faces go directly to the identity encoder. The live Verify preview stops at detection.

The pilot uses one supervised operator, one local gallery, at most 1,000 profiles and up to five photos per person. The backend enforces these limits. Run the backend natively on macOS for MPS, or in a Linux GPU container for CUDA. The UI proxies requests to the backend on the same origin. PostgreSQL is infrastructure. No third application service, background surveillance or automatic door control is planned.

## Implementation and acceptance criteria

| Milestone | Work | Exit condition |
| --- | --- | --- |
| 1. Local skeleton | Set up [UI](ui.md), [API](api.md), GPU-specific dependencies, local credentials and SQL migrations. Generate OpenAPI and TypeScript types. | Clean startup, health checks and UI fixtures against the v1 contract. |
| 2. Inference | Approve [checkpoints](research.md), pin hashes, validate input and output on [MPS and CUDA](gpu.md). | Both models run on the requested GPU. Invalid artifacts fail readiness. Registration and query preprocessing agree. |
| 3. Enrollment | Implement inspection, atomic uploads, duplicates, retries, deletion and expiry per the [storage design](storage.md). | Failed batches leave no records. A completed change is visible on the next request. |
| 4. Matching | Implement the [three decisions](pipeline.md) and webcam interactions. Use pgvector SQL as an independent scoring check. | No identity leaks in negative responses. An invalid policy disables only its mode. |
| 5. Evaluation | Freeze settings and run the [acceptance suite](validation.md) with a real webcam and authorized evaluation data. | Report errors, denominators, uncertainty, latency and residual risks separately for each mode and GPU. |

Before collecting real photos, confirm the intended data use, checkpoint terms, secure storage and a functioning deletion path. Before testing outside a supervised environment, review the [product boundaries](product.md), enrollment trust, access controls and capture security.

## Building the report

Run `tectonic docs/pipeline.tex` from the repository root. The source embeds the figures as TikZ and includes its own bibliography. XeLaTeX with TeX Gyre Termes and two passes is an alternative.
