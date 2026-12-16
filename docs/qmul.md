# Face recognition at native low resolution

[QMUL-SurvFace](https://qmul-survface.github.io/) contains face crops from surveillance cameras. [TinyFace](https://qmul-tinyface.github.io/) tests retrieval from a large image gallery. The same image can be easy to rank against a few alternatives and difficult to accept at a low false alarm rate. We therefore report verification and identification separately.

## What reaches the encoder

We verified the original ZIPs by SHA-256, read the released MAT labels and used only test crops. Both networks receive exactly the same RGB pixels. OpenCV resizes each supplied rectangle to 112 × 112 with bilinear interpolation. Each network sums its original and mirrored descriptors before L2 normalization. The [runner](../backend/face_search/benchmark_qmul.py) calls the service’s FP32 encoder path with CPU model fallback disabled. The [metrics](../backend/face_search/qmul_metrics.py) run offline on the host. Model loading checks the [published weight digests](checkpoints.md).

There is no new landmark fit, super-resolution, detector, pose estimate, frame pooling or photo quality gate. The service needs a 96-pixel face side in the **source** frame. Every test crop is smaller on at least one axis. Upsampling a 19-pixel crop supplies pixels to the network without restoring the lost detail. These tests isolate the encoders and cannot calibrate the webcam.

| Released test partition | Files | Short edge in pixels, min / median / max |
| --- | ---: | ---: |
| SurvFace verification | 10,051 | 6 / 19 / 93 |
| SurvFace gallery | 60,294 | 5 / 21 / 93 |
| SurvFace mated probes | 60,423 | 5 / 23 / 78 |
| SurvFace unmated probes | 121,736 | 3 / 22 / 93 |
| TinyFace matching gallery | 4,443 | 12 / 32 / 32 |
| TinyFace queries | 3,728 | 12 / 32 / 32 |
| TinyFace distractor gallery | 153,428 | 2 / 13 / 34 |

The [archive audit](results/qmul-audit.json) found **126 byte-identical files across the SurvFace mated and unmated probe sets**. No probe was identical to a gallery image. In TinyFace, **149 query rows** share bytes and a label with a gallery photo, representing 143 distinct files. The gallery has 2,569 labeled identities and the released probe array contains 2,563 distinct IDs. Exact-byte hashing cannot identify all near-duplicates, alternative encodings or overlap with model training.

## Verification on QMUL-SurvFace

Both the [RTX 4090 run](results/qmul-verification-rtx4090.json) and the [MPS run](results/qmul-verification-mps.json) used the 5,320 positive and 5,320 negative pairs in their MAT order. They reference 9,913 of the 10,051 available files. Each test fold shares 1,455–1,500 distinct image paths with its other nine folds. One negative pair repeats across folds 8 and 10. For each of the ten consecutive folds we selected the first maximum-accuracy Euclidean distance cutoff on the other nine folds and scored the held-out fold. The publisher's separate ROC sweep tests distances from 0.2 to 2.0 in steps of 0.001. At each target FAR, we report the first closest achieved rate. TAR counts accepted same-person pairs. The ROC uses the entire set. Its thresholds do not constitute held-out calibration.

| Measure on RTX 4090, CUDA 12.8, batch 128 | ArcFace iResNet-100 | LVFace-B |
| --- | ---: | ---: |
| Ten-fold mean accuracy | 62.857% | 70.122% |
| ROC area | 0.67900 | 0.76075 |
| True accepts at nominal 1% FAR | 439 / 5,320 (8.252%) | 845 / 5,320 (15.883%) |
| False accepts at that point | 54 / 5,320 (1.015%) | 54 / 5,320 (1.015%) |
| True accepts at nominal 0.1% FAR | 122 / 5,320 (2.293%) | 322 / 5,320 (6.053%) |
| False accepts at that point | 5 / 5,320 (0.094%) | 5 / 5,320 (0.094%) |

| Measure on M1 Pro, MPS, batch 32 | ArcFace iResNet-100 | LVFace-B |
| --- | ---: | ---: |
| Ten-fold mean accuracy | 62.613% | 70.094% |
| ROC area | 0.67884 | 0.76111 |
| True accepts at nominal 1% FAR | 436 / 5,320 (8.195%) | 827 / 5,320 (15.545%) |
| False accepts at that point | 52 / 5,320 (0.977%) | 53 / 5,320 (0.996%) |
| True accepts at nominal 0.1% FAR | 120 / 5,320 (2.256%) | 302 / 5,320 (5.677%) |
| False accepts at that point | 5 / 5,320 (0.094%) | 5 / 5,320 (0.094%) |

At the same five false accepts, LVFace-B accepted 200 more genuine pairs on CUDA and 182 more on MPS. Even on CUDA it missed 4,998 of 5,320 genuine pairs. The small number of false accepts, repeated images and low resolution rule out transferring this operating point to remote identity verification. The app uses cosine similarity. On two unit vectors a Euclidean cutoff `d` corresponds to cosine `1 − d²/2`, with the inequality reversed. This equivalence does not apply to unnormalized mean templates.

### Checking the input pixels

We repeated the [CUDA verification run at batch 32](results/qmul-verification-b32-rtx4090.json) to match the MPS batch size. CUDA produced the same ten-fold accuracy and counts at the two tabulated false accept rates at batches 32 and 128. A second MPS run reproduced the original MPS counts. The two batch-32 runs used the same archive, model hashes and OpenCV version, yet the ordered RGB byte streams differed **before the networks ran**.

| Host running OpenCV 5.1.0 | SHA-256 of all 10,051 resized RGB inputs in order |
| --- | --- |
| Linux x86-64 with RTX 4090 | `443559e6abc48515d0b67eead55339d72adf447da4d5fc80708bf03aeb55c0f2` |
| macOS arm64 with MPS | `c9daa2920438cb83f6151fc65dd7a075c7d4ea71bfe369347b306c1f9fe4c7f0` |

This rules out an explanation based solely on GPU arithmetic. The hashes cover decoding, resizing and channel conversion together. They cannot establish which operation changed a pixel or how much it affected the final score. The first batch-128 jobs recorded the archive digest only. Before migrating a calibrated service, compare the same decoded pixel tensors, aligned crops, embeddings and final decisions on both hosts. Re-evaluate the entire capture policy on the target device.

## Identification protocols

**Single reference.** A separate diagnostic orders filenames by SHA-256 with the prefix `single-v1/`, selects one reference and one query per registered ID and hashes the MAT IDs into three galleries of 1,000. We take one non-duplicate query per outsider filename prefix and assign these queries to galleries in round-robin order. The 2,320 prefixes comprise 2,319 numeric labels and one shared prefix for 28,476 anonymous distractor files. The experiment uses just one anonymous file. The full protocol below retains all outsider rows. The [GPU scorer](../backend/face_search/benchmark_lfw.py) compares against all 1,000 people in the selected gallery. This tests the fixed score and runner-up margin on single crops. It bypasses all video checks and differs from the published multi-photo protocol.

The [single-reference MPS run](results/qmul-single-mps.json) covers 3,000 known and 2,320 outside searches. Before rejection, ArcFace ranked 102 known people first (3.400%) and LVFace-B ranked 248 first (8.267%). The fixed policy rejects most of those successes.

| Encoder | Score | Lead | Correct / 3,000 | Wrong name / 3,000 | False names / 2,320 | FPIR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ArcFace | 0.450 | 0.08 | 38 | 58 | 58 | 2.500% |
| ArcFace | 0.379 | 0.08 | 40 | 63 | 68 | 2.931% |
| ArcFace | 0.450 | 0 | 89 | 2,612 | 2,063 | 88.922% |
| LVFace-B | 0.450 | 0.08 | 74 | 143 | 128 | 5.517% |
| LVFace-B | 0.379 | 0.08 | 108 | 181 | 171 | 7.371% |
| LVFace-B | 0.450 | 0 | 109 | 1,250 | 994 | 42.845% |

For LVFace-B, reducing the cutoff added 34 correct names, 38 wrong names on known people and 43 false names on outsiders. The 0.379 setting was fitted on seven-person galleries. We deliberately tested it outside that scope to assess transfer. The zero-lead comparison still requires a unique winner. This result argues for reacquiring small faces before recognition and measuring errors on the actual camera.

**SurvFace open set.** Follow the [released protocol](https://qmul-survface.github.io/protocols.html). Compute one arithmetic mean of unit vectors per registered ID, without renormalizing. Rank by Euclidean distance. Count a true identification only if the mate lies within the requested rank and below the distance cutoff. An unmated query contributes a false identification when any template passes. The archive uses 3,000 gallery IDs and 182,159 probes. We follow the actual files when counts differ from article summaries.

The MATLAB script uses `mean(A)`, which [reduces the first nonsingleton dimension](https://www.mathworks.com/help/matlab/ref/double.mean.html). For the 988 IDs with a single gallery row, the result becomes a scalar repeated across the row. This affects 2,512 mated queries. Our primary calculation uses the mean **over photos** even for one reference. The separate `matlab_default_mean` calculation emulates the published script’s corner case. Report rank 1 for automatic name suggestions and rank 20 for comparison with the [challenge](https://qmul-survface.github.io/benchmark.html).

### RTX 4090 results on all 242,453 identification images

The [paired run](results/qmul-survface-rtx4090.json) used CUDA 12.8, PyTorch 2.11.0+cu128, batch 128 and two views. We scored 60,423 mated and 121,736 unmated probes against templates from 60,294 gallery images. The closest grid point may lie above or below the nominal FPIR. We show achieved rates, not guaranteed limits. Rank-1 TPIR is the fraction of all mated probes that both passed the threshold and placed the correct ID first. Rank 20 allows the correct ID anywhere in a 20-person shortlist.

| Target FPIR | Model | Actual FPIR | False names | Rank-1 TPIR | Rank-20 TPIR |
| ---: | --- | ---: | ---: | ---: | ---: |
| 30% | ArcFace | 29.9164% | 36,419 | 1.4945% | 4.0845% |
| 30% | LVFace-B | 29.9829% | 36,500 | 4.3543% | 6.6812% |
| 20% | ArcFace | 20.0319% | 24,386 | 1.0162% | 2.6215% |
| 20% | LVFace-B | 20.0984% | 24,467 | 3.1445% | 4.5695% |
| 10% | ArcFace | 9.9987% | 12,172 | 0.5792% | 1.2743% |
| 10% | LVFace-B | 9.9305% | 12,089 | 1.7609% | 2.3385% |
| 1% | ArcFace | 0.9882% | 1,203 | 0.0645% | 0.0794% |
| 1% | LVFace-B | 0.9882% | 1,203 | 0.3211% | 0.3426% |
| 0.3% | ArcFace | 0.2982% | 363 | 0.0116% | 0.0116% |
| 0.3% | LVFace-B | 0.2998% | 365 | 0.1655% | 0.1688% |

Before thresholding, rank 1 was 4.768% for ArcFace and 12.287% for LVFace-B. At the strictest point, correct first-place identifications fell to seven and 100 respectively. Removing 126 overlapping files from each probe set left those counts unchanged. With the literal MATLAB singleton behavior, rank-20 TPIR near 1% FPIR was 0.0861% and 0.3492%. This detail does not explain the low acceptance rate.

For context, the [published challenge table](https://qmul-survface.github.io/benchmark.html) lists CentreFace at 3.1% rank-20 TPIR at 1% FPIR. Even this historical result exceeds both local runs. Our direct-resize experiment uses off-the-shelf weights without surveillance training or extra geometric alignment. It cannot isolate the effect of architecture, training or landmark alignment. A stronger evaluation would reserve the official training partition for domain adaptation under suitable rights and leave the test protocol frozen.

### Retrieval against a large gallery

**TinyFace closed set.** Rank all 157,871 gallery images independently. Every probe has a mate. Cumulative match at rank k counts the fraction of probes with a correct gallery photo in the first k places. Mean average precision uses the archive’s trapezoidal integration at each relevant hit. This test cannot measure false names on outsiders.

The [RTX 4090 run](results/qmul-tinyface-rtx4090.json) scored all 3,728 queries against the 4,443 labeled references and 153,428 distractors. Both encoders matched all 149 byte-identical gallery copies at rank 1. Keeping the gallery intact and removing those queries leaves 3,579 probes across 2,446 distinct IDs.

| Model and query set | Rank 1 | Rank 5 | Rank 10 | Rank 20 | mAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| ArcFace, released | 24.517% | 30.553% | 33.155% | 35.891% | 17.380% |
| LVFace-B, released | 42.436% | 48.739% | 50.912% | 52.897% | 33.640% |
| ArcFace, copies excluded | 21.375% | 27.661% | 30.372% | 33.222% | 14.470% |
| LVFace-B, copies excluded | 40.039% | 46.605% | 48.868% | 50.936% | 31.319% |

After excluding the copies, LVFace-B retrieved the correct person first for 1,433 probes versus 765 for ArcFace. The 668 additional first-place hits are promising for a human-reviewed shortlist. Both models still missed more than half of the first choices.

For both full protocols, keep the release order as the primary result. The separate `without_cross_partition_copies` analysis removes the overlapping rows from both SurvFace probe sets or from the TinyFace probes while retaining the original galleries. These sensitivity analyses reuse images and must not be combined with the primary counts.

## Reproduction

Use the original author download pages above. Put the two archives in the ignored directory below, preserving their bytes. Review the [research terms](commercial-readiness.md) first. Run from the repository root with Python 3.12, uv and the indicated GPU. The two model preparation commands also prepare detector weights for the service. The benchmark loads only the two encoders.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
unset FACE_PIPELINE_CONFIG FACE_ENCODER FACE_PROTOCOL FACE_POSE
root="$PWD/.local/qmul"
mkdir -p "$root"
device=mps
batch=32
cd backend
FACE_ENCODER=arcface FACE_PROTOCOL=flip uv run --locked python ../scripts/prepare_models.py \
  --research-only --device "$device" --output "$root/cnn"
FACE_ENCODER=lvface-b FACE_PROTOCOL=flip uv run --locked python ../scripts/prepare_models.py \
  --research-only --device "$device" --output "$root/vit"
uv run --locked python -m face_search.qmul_audit \
  --survface "$root/QMUL-SurvFace-v1.zip" --tinyface "$root/tinyface.zip" \
  --output "$root/audit.json"
for task in verification single survface tinyface
do
  archive="$root/QMUL-SurvFace-v1.zip"
  if [ "$task" = tinyface ]; then archive="$root/tinyface.zip"; fi
  uv run --locked python -m face_search.benchmark_qmul "$task" \
    --archive "$archive" --cnn "$root/cnn" --vit "$root/vit" \
    --device "$device" --batch "$batch" --output "$root/$task.json"
done
```

On NVIDIA select `device=cuda:0` and choose a batch that fits the GPU. Flip mode doubles the number of views per batch. The program reads from ZIP without extracting files to disk. It retains one network’s embeddings in process memory and exports aggregate metrics only. Use a different output directory for every device or run.

## References and limits

- Z. Cheng, X. Zhu and S. Gong. [Surveillance Face Recognition Challenge](https://arxiv.org/abs/1804.09691), 2018. See the included MATLAB evaluation programs for the executable protocol.
- Z. Cheng, X. Zhu and S. Gong. [Low-Resolution Face Recognition](https://www.eecs.qmul.ac.uk/~sgg/papers/ChengEtAl_ACCV2018.pdf), ACCV 2018.
- [NIST FRTE 1:N](https://pages.nist.gov/frvt/html/frvt1N.html) uses a separate submission process. NIST [ended distribution of IJB-A/B/C](https://www.nist.gov/programs-projects/face-challenges) in 2023. No local IJB or official NIST result is claimed. Paper results are [listed separately](research/frontier.md).
