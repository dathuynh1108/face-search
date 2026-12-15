# Backend

The planned Python service runs FastAPI and both PyTorch networks in one process per GPU. Use native MPS on Apple Silicon and CUDA on NVIDIA. PostgreSQL with pgvector is the system of record. There is no separate inference service or CPU inference mode.

| Responsibility | Specification |
| --- | --- |
| HTTP, authorization and input limits | [API v1](../docs/api.md) |
| RetinaFace, alignment, ArcFace and decisions | [Image pipeline](../docs/pipeline.md) |
| GPU setup, batching and readiness | [MPS and CUDA](../docs/gpu.md) |
| Profiles, exact retrieval and deletion | [Storage](../docs/storage.md) |
| Calibration and software acceptance | [Validation](../docs/validation.md) |

This directory contains the service specification only. Keep checkpoints outside Git, verify their checksums on startup and apply schema migrations before serving traffic.
