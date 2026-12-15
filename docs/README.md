# Face Search implementation specification

[Run the pilot](running-cuda.md) · [Model provenance](checkpoints.md) · [GPU measurements](benchmarks.md) · 15 December 2026

[Technical report (PDF)](pipeline.pdf) · [Single-file LaTeX source](pipeline.tex) · [Product scenarios](product.md) · [Research by use case](research/README.md)

## What the demo should do

An operator clicks **Add photos**, enrolls A and searches using a fresh webcam capture. The operator can inspect a shortlist with Search, ask Identify for one suggestion or select A before running Verify. If B is outside the gallery, Identify can return unknown. Verifying B against A must never reveal who B might be. After enrollment, B should be searchable immediately. Deleting B removes that profile from subsequent requests.

## Pipeline by step

| Step | Selected method | Output and alternatives to evaluate |
| --- | --- | --- |
| 1. Capture | React, browser MediaDevices API, **Add photos** | [Live camera overlays](ui.md#live-camera-overlays), three-frame manual capture or 1–5 enrollment images. [Video sampling](research/video.md) |
| 2. Face detection | RetinaFace ResNet-50, PyTorch FP32 at 640×640 | Boxes, scores and five landmarks. Compare [SCRFD KPS and YOLO face detectors](research/detection-alignment.md). |
| 3. Face alignment | Five-point similarity transform, GPU affine grid and bilinear sampling | A 112×112 RGB crop. [Geometry and OpenCV reference](pipeline.md) |
| 4. Quality | Size, pose, illumination and blur checks | Accept or prompt for a better photo. Compare [OFIQ, MR-FIQA and ViTNT-FIQA](research/quality.md). |
| 5. Recognition | iResNet-100 trained with ArcFace loss | Each crop becomes 512 features. Compare [LVFace-B/L, AdaFace and QCFace](research/encoders.md). |
| 6. Embedding | Row-wise L2 normalization and consistency across frames | One FP32 unit vector per accepted face. Test [multi-reference aggregation](research/identity-ranking.md). |
| 7. Storage | PostgreSQL and pgvector | Store the enrolled crop and vector(512) with its [profile and version](storage.md). Discard queries. |
| 8. Retrieval | Exact batched cosine on the GPU, grouped by person | Search and Identify use the eligible gallery. Verify loads one claimed ID. [ANN alternatives](research/vector-search.md) |
| 9. Decision | Mode-specific thresholds and rejection rules | Search returns a list. [Identify](research/open-set.md) and [Verify](research/verification.md) use separate decisions and evaluation protocols. |

A real office or remote identity workflow also needs [capture integrity and presentation attack detection](research/liveness.md). The three JPEGs in the supervised demo do not establish liveness.

## Architecture

```mermaid
flowchart TD
    subgraph ui["Web UI · React"]
        A["Add photos"] --> B["Inspect and confirm"]
        C["Local webcam preview"] --> D["Live frames or a manual three-frame capture"]
    end
    subgraph backend["Backend · FastAPI and PyTorch on MPS or CUDA"]
        E["Request and consent checks"] --> F["RetinaFace R50"]
        F --> G["Five-point alignment and quality"]
        G --> H["ArcFace iResNet-100 and L2 normalization"]
        H --> I["Enroll"]
        H --> J["Search or Identify"]
        H --> K["Verify claimed ID"]
    end
    B --> E
    D --> E
    I --> L[("PostgreSQL and pgvector")]
    L -->|Eligible gallery| J
    L -->|Claimed profile| K
```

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
