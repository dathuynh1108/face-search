# Face Search

A webcam pilot for searching an enrolled gallery, identifying a visitor at an office entrance, and checking whether someone matches a claimed account.

**[Read the illustrated technical report](docs/pipeline.pdf)** · [LaTeX source](docs/pipeline.tex) · [Implementation specification](docs/README.md) · [Research guide](docs/research/README.md)

| Mode | Question | Result |
| --- | --- | --- |
| Search · 1:N | Who looks similar? | Up to three distinct profiles for an operator to review |
| Identify · 1:N | Is this visitor in the gallery? | One suggested identity or an unknown result |
| Verify · 1:1 | Does this person match the claimed account? | A comparison against that profile alone |

**RetinaFace** finds the face and five landmarks. A similarity transform aligns it to a 112×112 crop. **iResNet-100 trained with ArcFace** produces a 512-dimensional embedding. The backend compares embeddings on Apple MPS or NVIDIA CUDA. PostgreSQL with pgvector stores the enrolled gallery.

The monorepo defines two application services. The [web UI](ui/README.md) captures video and lets an operator **Add photos** to a new or existing profile. The [backend](backend/README.md) hosts the API and both models in one process.

This is the planning release. It includes research, contracts, an evaluation plan and [synthetic MPS checks](docs/gpu.md). The applications, model weights, recognition benchmarks and CUDA deployment are still to come. A suggested match cannot authorize entry or complete eKYC.
