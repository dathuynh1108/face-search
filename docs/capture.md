# What the webcam pipeline measures

The [capture runner](../backend/face_search/benchmark_capture.py) uses the service's JPEG decoder, RetinaFace R50 detector, five-point OpenCV warp, image checks, 6DRepNet, flip encoder and exact GPU matcher. We measured actual code paths with archived photographs. We did not capture new webcam video. Each reported timing excludes camera exposure, frame sampling intervals, browser work, transport, API queueing and PostgreSQL.

## NVIDIA GeForce RTX 4090

The paired comparison ran sequentially on one rented RTX 4090 (24 GB) with CUDA 12.8, PyTorch 2.11.0+cu128 and FP32. The gallery for the live timing contained seven registered people with one reference each. The [ArcFace run](results/capture-arcface-rtx4090.json) and [LVFace-B run](results/capture-lvface-b-rtx4090.json) record the checkpoint hashes, capture-rule hash, accepted frames and peak allocated GPU memory. The [M1 Pro run](results/capture-lvface-b-mps.json) is a separate reference.

We synchronized the device before and after each measured call, warmed up 20 times and collected 100 measurements per path. Times below are milliseconds per call. Percentiles use the nearest rank. No concurrent camera load was applied.

| Model | Path | p50 | p95 | p99 |
| --- | --- | ---: | ---: | ---: |
| ArcFace | Steady live frame | 25.842 | 26.904 | 32.838 |
| ArcFace | One enrollment photo | 29.726 | 34.947 | 35.583 |
| ArcFace | Three images to embeddings | 39.186 | 39.767 | 40.030 |
| LVFace-B | Steady live frame | 23.437 | 26.438 | 27.557 |
| LVFace-B | One enrollment photo | 26.798 | 29.174 | 31.806 |
| LVFace-B | Three images to embeddings | 38.368 | 48.477 | 58.143 |

- **Live replay** times one frame from JPEG decoding through face detection, alignment, quality checks, pose, recognition, association, cached gallery matching and the decision. One accepted reference repeats on an already stable track to exercise the same computation each time. The first name requires at least three usable observations. The replay measures steady-state compute cost only.
- **One enrollment photo** includes portrait encoding and content authentication. It excludes the database transaction.
- **Three images** measures one batched call from JPEGs to embeddings. We cycled through the first 12 accepted references in four groups. These compute-only groups contain different people and stop before matching. All 300 frames reached the encoder. This isolates the cost of a successful vision path. The accuracy experiment below uses three photographs of the same individual.

### Network execution on CUDA

CUDA events surround the forward pass of each module. The encoder sees two input views per face. The three-image path uses one detector batch of three, one pose batch of three and six encoder views. Kernel times exclude some host work and image transformations. The sum of per-module percentiles does not equal the wall-clock percentile.

| Model | Photos | Detector p50 / p95 | Pose p50 / p95 | Encoder p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| ArcFace | 1 | 7.339 / 8.599 | 2.225 / 2.570 | 10.567 / 11.724 |
| ArcFace | 3 | 11.977 / 12.221 | 3.870 / 4.031 | 10.634 / 11.030 |
| LVFace-B | 1 | 7.359 / 8.096 | 2.223 / 2.508 | 7.923 / 8.719 |
| LVFace-B | 3 | 12.039 / 12.498 | 3.960 / 4.133 | 8.440 / 10.321 |

## What happened to the original inputs?

The [LFW archive and label split](lfw-1n.md) are the same ones used for calibration research. Only held-out labels were eligible. We fixed the photo order by hash, kept up to four distinct images per person and tried to enroll the first of four. There was no replacement for an unsuccessful enrollment. Everyone with three images was an outsider. We retained **all** attempts after enrollment, including retries. The experiment uses nine galleries with disjoint registered identities, each with seven members. It is a new diagnostic on previously studied labels.

| Step | Enrollment | Query frames |
| --- | ---: | ---: |
| Input photos | 305 | 624 |
| Multiple faces | 66 | 126 |
| Face or eye distance too small | 173 | 326 |
| Excessive roll | 1 | 2 |
| Five-point alignment attempted | 65 | 170 |
| Blur rejected after alignment | 1 | 5 |
| Yaw and pitch checked on original head | 64 | 165 |
| Pose rejected | 1 | 2 |
| Reached embedding | 63 | 163 |

The 63 registered participants each supplied one three-still attempt. Another 145 three-still attempts came from outsiders. A multi-face image forces a retry. Otherwise the service needs at least two usable frames, inter-frame cosine ≥ 0.40, the same leader in every usable frame, and a lead ≥ 0.08. Each encoder saw the same attempts with both score cutoffs. The second cutoff tests transfer of a seven-person LVFace-B trial. It has no independent calibration on NVIDIA.

| Model | Cutoff | Correct / 63 | Known retries | Known returned unknown | False name / 145 | Outside retries | Outside returned unknown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ArcFace | 0.450 | 12 | 50 | 1 | 0 | 134 | 11 |
| ArcFace | 0.379 | 12 | 50 | 1 | 0 | 134 | 11 |
| LVFace-B | 0.450 | 12 | 50 | 1 | 0 | 137 | 8 |
| LVFace-B | 0.379 | 12 | 50 | 1 | 0 | 137 | 8 |

No known query produced a wrong name. The 50 known retries came from multiple faces (30) and insufficient size (20). The unknown result did not change at the lower score. ArcFace completed 11 outside comparisons and LVFace-B completed eight. A retry is a failure to complete the attempt and cannot be counted as a successful rejection.

The low number of completed attempts makes a small false identification rate impossible to establish here. Use actual camera visits to measure retries, time to a name and whether any false name appears during a visit. The [calibration notes](calibration-evidence.md) explain the denominators and sample sizes.

### Why the low-resolution numbers look different

We took the first 768 SurvFace verification images ordered by SHA-256 of their archive paths. Some files with a JPG extension contain PNG data. We decoded and re-encoded every sample as JPEG at quality 95 with the original dimensions to match the webcam transport. The service evaluated one face per frame under the manual Identify rules. Batching in threes here is for detection only.

| First reason for rejection | Frames |
| --- | ---: |
| No face | 310 |
| More than one face | 13 |
| Weak detection | 73 |
| Face too small | 372 |
| **Reached alignment** | **0 / 768** |

There is no recognition accuracy to calculate from these 768 rejected inputs. The [QMUL encoder study](qmul.md) deliberately bypasses acquisition to answer a different question.

## Reproduce

Use the [LFW archive](lfw-1n.md), [SurvFace ZIP](qmul.md) and approved experiment weights. Run from the repository root. Use a new output directory. The commands generate research policies for the specified GPU. Do not install these artifacts in a running service.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
unset FACE_PIPELINE_CONFIG
export FACE_PROTOCOL=flip FACE_POSE=6drepnet-v1
root="$PWD/.local/capture-study"
device=cuda:0
lfw="$PWD/.local/bench-lfw/lfw.tgz"
surv="$PWD/.local/qmul/QMUL-SurvFace-v1.zip"
mkdir -p "$root"
cd backend
for FACE_ENCODER in arcface lvface-b
do
  export FACE_ENCODER
  out="$root/$FACE_ENCODER"
  uv run --locked python ../scripts/prepare_models.py --device "$device" \
    --research-only --output "$out/models"
  for cutoff in 0.45 0.379
  do
    uv run --locked python -m face_search.calibration experimental \
      --output "$out/$cutoff.json" --runtime "$device" --policy-id "$FACE_ENCODER-study-$cutoff" \
      --gallery-min 7 --gallery-max 7 --photos-max 1 --rho 0.4 \
      --search-tau 0.35 --identify-tau "$cutoff" --identify-single-tau 0.5 \
      --identify-delta 0.08 --verify-tau 0.45
  done
  uv run --locked python -m face_search.benchmark_capture \
    --device "$device" --models "$out/models" --lfw "$lfw" --survface "$surv" \
    --policy "$out/0.45.json" --comparison-policy "$out/0.379.json" \
    --timing --output "$out/capture.json"
done
```

The benchmark keeps derived photos and embeddings in memory. The JSON output contains aggregate counts and timings. The service’s [configuration files](../backend/POLICY.md) specify which gates and policies are compatible. The [original HTTP timings](benchmarks.md) used an older configuration on MPS.
