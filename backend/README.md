# Backend

FastAPI and PyTorch run in one Python 3.12 worker per GPU. Use native Apple Silicon MPS or NVIDIA CUDA with FP32 inference. PostgreSQL 16 with pgvector holds enrollment records. The worker refuses to start without a compatible gallery, verified checkpoints and the requested GPU.

[Setup and launch](../docs/running-cuda.md) · [Checkpoint provenance](../docs/checkpoints.md) · [Decision policy](POLICY.md) · [OpenAPI](openapi.json) · [HTTP examples](../docs/api.md)

| Path | Responsibility |
| --- | --- |
| [main.py](face_search/main.py), [uploads.py](face_search/uploads.py) | Operator access, origin checks and bounded multipart handling |
| [service.py](face_search/service.py) | Enrollment, capture, gallery revisions and cache invalidation |
| [worker.py](face_search/worker.py) | One GPU thread, one waiting request, deadlines, cancellation and shutdown |
| [pipeline.py](face_search/pipeline.py), [pipeline and policy JSON](config/) | Validated model selection, capture gates, tracking and per-mode thresholds |
| [networks.py](face_search/networks.py), [artifacts.py](face_search/artifacts.py) | RetinaFace R50, iResNet-100 or [LVFace-B](../docs/lvface.md), strict loading and warm-up |
| [vision.py](face_search/vision.py) | Decode, letterbox, face selection, five-point alignment, quality checks and normalized embeddings |
| [pose.py](face_search/pose.py) | Optional 6DRepNet head crops, rotation decoding and per-mode yaw and pitch limits |
| [matching.py](face_search/matching.py), [calibration.py](face_search/calibration.py) | Exact matching and separate operating points for each mode |
| [store.py](face_search/store.py), [migrations](migrations/) | Atomic writes, idempotency, expiry, deletion, revisions and the SQL scoring reference |

## Checks

See [encoder protocols](../docs/recognition-protocols.md) for the reference bundles. Select a [pipeline file](POLICY.md#pipeline-and-threshold-files) with `FACE_PIPELINE_CONFIG` and set `FACE_TEST_MODELS` to the matching bundle. The existing `FACE_ENCODER`, `FACE_PROTOCOL` and `FACE_POSE` variables also work when no explicit pipeline file is selected. The [capture study](../docs/capture.md) and [QMUL study](../docs/qmul.md) exercise different parts of the same implementation.

Run from this directory. Set `FACE_TEST_DSN` to an **isolated disposable database** with permission to install pgvector and create schemas. Tests create a random schema per case and remove it on exit. Leave this variable unset to skip database tests. The trained integration test also needs `FACE_TEST_MODELS` and `FACE_TEST_DEVICE`.

```sh
uv sync --locked
uv run --locked ruff check . ../scripts
uv run --locked ruff format --check . ../scripts
export FACE_TEST_MODELS=../.local/models FACE_TEST_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=0
uv run --locked python -m pytest -q -rs
uv run --locked python -m face_search.main
(cd ../ui && npm run generate && npm run build)
```

For NVIDIA, set `FACE_TEST_DEVICE=cuda:0`. Tests for the other hardware backend will skip. The optional conversion dependencies are needed only to prepare AuraFace. [Reproduce the GPU timing runs](../docs/benchmarks.md).
