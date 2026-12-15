# Face Search

A local, supervised webcam pilot for an office gallery. Sign in, choose **Add photos**, check one to five reference images, and confirm that they show the same person. A successful save makes that profile searchable on the next capture.

**[Try LVFace-B on MPS or CUDA](docs/lvface.md)** with `FACE_ENCODER=lvface-b`. This option replaces the recognition backbone with ByteDance's pretrained Vision Transformer. It uses a separate gallery and policy. ArcFace remains the default when the variable is unset.

**[Run the pilot on MPS or CUDA](docs/running-cuda.md)** · [Measurements](docs/benchmarks.md) · [Technical report](docs/pipeline.pdf) · [LaTeX](docs/pipeline.tex) · [Specification](docs/README.md) · [Research](docs/research/README.md)

| Mode | Question | Result |
| --- | --- | --- |
| Find candidates · 1:N | Who looks similar? | Up to three distinct profiles for an operator to review |
| Identify · 1:N | Is this visitor in the gallery? | One suggested identity, an unknown result or a request to try again |
| Verify · 1:1 | Does this person match the claimed account? | A decision against the selected profile alone |

Choose **Identify → Start camera → Live identification** to see boxes and names on the video. **Find candidates** shows the same overlay and keeps the Search button for a ranked list. **Verify** previews face boxes only. **Single capture** keeps all frames local to the browser until an explicit request.

The [React UI](ui/README.md) sends one JPEG at a time over a local WebSocket during live identification. Manual comparisons send three JPEGs together. The [FastAPI backend](backend/README.md) runs both networks. **RetinaFace ResNet-50** detects the face and five landmarks. A similarity transform aligns a 112×112 crop. **iResNet-100 trained with ArcFace** produces a 512-dimensional vector. The backend normalizes the vector and performs exact cosine comparisons on MPS or CUDA. PostgreSQL with pgvector stores the enrolled crops and vectors.

An operator can delete any profile. Profiles expire after 30 days. The pilot discards query frames and does not record video. Protect the database volume and operator code. Use only data approved for the experiment.

The [published weights](docs/checkpoints.md) and experimental thresholds are for supervised research. The demo lacks liveness, capture integrity and identity-document validation. A suggestion cannot grant entry or complete eKYC. See the [evaluation plan](docs/validation.md) before considering real-world use.
