# Recognition protocols

The detector and the encoder have separate jobs. RetinaFace detects a box and five landmarks in the unmirrored camera image. The encoder sees only the aligned RGB crop. Each process selects one encoder and one protocol at startup. This selection applies to enrollment, re-encoding, single capture and every face in live mode.

| FACE_ENCODER | FACE_PROTOCOL | Processing | Pipeline ID |
| --- | --- | --- | --- |
| lvface-b | single | ByteDance single image | `retina-r50-lvface-b-glint360k-single-v2` |
| lvface-b | flip | ByteDance IJB-C view fusion | `retina-r50-lvface-b-glint360k-flip-v2` |
| arcface | single | InsightFace single image | `retina-r50-arc-ir100-single-v2` |
| arcface | flip | InsightFace IJB-C view fusion | `retina-r50-arc-ir100-flip-v2` |
| auraface | single | InsightFace FaceAnalysis with the AuraFace encoder | `retina-r50-aura-ir100-single-v2` |

The [pipeline JSON](../backend/POLICY.md#pipeline-and-threshold-files) controls these settings. The default file selects `legacy` for v1 compatibility unless an environment override selects another protocol. Legacy uses GPU floating-point resampling, one encoder view and JPEG storage. An unsupported option fails before loading a gallery. Every supported combination has a distinct pipeline ID, even when it shares checkpoint bytes.

## From an image to a vector

For the reference paths, the host uses the existing decoded BGR array and five predicted points for scikit-image similarity estimation and OpenCV's 112 × 112 bilinear warp with a black border. This reproduces the upstream uint8 sampling convention. The host transfers the ten landmark coordinates from the device and sends the small RGB crop back. RetinaFace, NMS, the recognition network, vector normalization and matching run on MPS or CUDA. Model inference has no CPU fallback.

- [LVFace](https://github.com/bytedance/LVFace/blob/80bd20c8bb78e56eb708941180d800a27c396a6b/inference.py#L18-L23) and [ArcFace](https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/inference.py) use RGB NCHW pixels scaled by `(x / 255 - 0.5) / 0.5`. The single-image examples expect a face crop. We align the camera image before this step.
- The [LVFace](https://github.com/bytedance/LVFace/blob/80bd20c8bb78e56eb708941180d800a27c396a6b/eval_ijbc.py#L389-L410) and [ArcFace](https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/eval_ijbc.py#L387-L408) flip paths pair each aligned crop with its horizontal reflection. For each face we add both raw features and L2-normalize once. The same operation runs on the gallery and query sides. One photo produces one stored 512-D vector. Its mirror is temporary.
- [AuraFace](https://huggingface.co/fal/AuraFace-v1) uses the [InsightFace wrapper](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/arcface_onnx.py) convention with RGB, mean 127.5 and scale 1/127.5. The pilot keeps its RetinaFace detector and the converted native GPU encoder.

New reference enrollments save only the metadata-free aligned 112 × 112 RGB portrait in lossless PNG and its embedding, along with the normal gallery metadata. Re-encoding reads stored portraits directly without a second alignment. It preserves existing JPEG bytes. Lost detail can only be recovered from the original photo. Video, query crops and reflected views are transient.

## Head pose

The optional [6DRepNet](https://github.com/thohemp/6DRepNet) check estimates yaw (turning left or right) and pitch (looking up or down). The existing roll limit uses the line between the eyes. The pilot applies the following experimental limits to absolute angles, accepting equality.

| Operation | Yaw | Pitch | Roll | Reason |
| --- | ---: | ---: | ---: | --- |
| Inspect or enroll | 35° | 25° | 20° | Allow a moderately turned alternate reference. |
| Manual Search | 70° | 40° | 20° | Return candidates for a human to review, including side views. |
| Identify and live names | 45° | 30° | 20° | Wait for a clearer view before displaying a name. |
| Verify capture | 20° | 20° | 20° | Request a frontal view for a cooperative one-to-one comparison. |

RetinaFace supplies unmirrored boxes in source coordinates. After basic quality checks, the worker expands each box horizontally by 20% of its height and vertically by 20% of its width on each side, clipping at image boundaries. It feeds the original unaligned head region through the [RGB preprocessing](https://github.com/thohemp/6DRepNet/blob/master/sixdrepnet/regressor.py) with short-side resize to 224, center crop, and ImageNet normalization. One GPU batch covers all remaining faces. The network predicts two 3D vectors. Orthogonalizing them yields a rotation matrix from which the worker computes yaw and pitch. These are estimates and can vary with box position and occlusion.

An out-of-range angle skips the identity encoder for that face. Live mode clears only that track's evidence and shows a corrective message on the current box. The Verify preview remains detection-only. The existing manual capture rule still requires at least two usable frames, while live names require three consecutive observations. The filter neither ranks historical frames nor changes cosine scores. It stores no head regions or angles.

To enable pose filtering, set `FACE_POSE=6drepnet-v1` before preparing the bundle and generating the policy below. Keep the same setting in the running process or Compose environment. The default is `off`. Use a separate bundle directory and policy ID for each filter. The [pinned weights](checkpoints.md#optional-head-pose-model) are required at startup when enabled. The same gallery can be reused with the same encoder and protocol. Switching the filter alone requires no gallery migration. Retain the previous bundle to restore its settings.

## Live identification and offline evaluation

Live mode sends one new JPEG per request. Each recognized track keeps two previous descriptors. The latest response supplies the box. We never average box coordinates over time. A failed quality check, ambiguous association, gap over 0.8 seconds, missing face or gallery change resets that history. The UI discards a response once the capture is 750 ms old.

The live name still uses the [pilot decision rules](../backend/POLICY.md) across three consistent observations. Each observation must clear both the identity cutoff and the required lead over the second person in a multi-person gallery. A manual Search has its own cutoff. Live mode on the Find candidates tab uses Identify for names.

The offline benchmark additionally follows [IJB-C template aggregation](https://github.com/bytedance/LVFace/blob/80bd20c8bb78e56eb708941180d800a27c396a6b/eval_ijbc.py#L218-L247). For a known subject, each raw flip sum is multiplied by its detection score. We average within each video, count each still as one medium, sum across media and normalize once. The score is the cosine between two templates. Running the [vision benchmark](../backend/face_search/benchmark_vision.py) with `FACE_PROTOCOL=flip` adds `synthetic_ijb_pooling` to the output. These fixture clips have known grouping and use RetinaFace scores. Production decisions continue to use per-frame evidence.

## Configure a new gallery

From the repository root, select a row in the table. Use a new Compose project, free local ports and the [secret configuration](running-cuda.md#configure-secrets-and-artifacts). This example selects LVFace-B flip.

```sh
export FACE_ENCODER=lvface-b FACE_PROTOCOL=flip FACE_DEVICE=mps
export FACE_POSE=6drepnet-v1
export PYTORCH_ENABLE_MPS_FALLBACK=0
export COMPOSE_PROJECT_NAME="face-search-$FACE_ENCODER-$FACE_PROTOCOL"
export FACE_BUNDLE_DIR="./.local/options/$FACE_ENCODER-$FACE_PROTOCOL-$FACE_POSE"
mkdir -p "$FACE_BUNDLE_DIR/models" "$FACE_BUNDLE_DIR/policies"
(
  set -e
  cd backend
  uv run --locked python ../scripts/prepare_models.py --device "$FACE_DEVICE" \
    --research-only --output "../$FACE_BUNDLE_DIR/models"
  uv run --locked python -m face_search.calibration experimental \
    --runtime "$FACE_DEVICE" --policy-id "$FACE_ENCODER-$FACE_PROTOCOL-$FACE_POSE-${FACE_DEVICE%:*}-trial" \
    --output "../$FACE_BUNDLE_DIR/policies/policy.json" --rho 0.40 --search-tau 0.35 \
    --identify-tau 0.45 --identify-single-tau 0.50 --identify-delta 0.08 --verify-tau 0.45
)
```

Use `cuda:0` on NVIDIA. For a fresh AuraFace conversion add `--group conversion` to the preparation invocation as described in [checkpoints](checkpoints.md). For a new database in a dedicated cluster, initialize once using the same shell.

```sh
(
  set -e
  pipeline=$(cd backend && uv run --locked python -c 'from face_search.domain import PIPELINE_ID; print(PIPELINE_ID)')
  docker compose up -d --wait db
  for file in 001_gallery.sql optional/reference.psql 002_runtime.psql
  do
    docker compose exec -T db psql -X -v ON_ERROR_STOP=1 -v pipeline_id="$pipeline" \
      --username face_search --dbname face_search < "backend/migrations/$file"
  done
)
```

Set `FACE_MODELS` and `FACE_POLICY` to the absolute paths of the selected bundle's models directory and policy file when running natively. Compose mounts both from `FACE_BUNDLE_DIR`. Keep the selected encoder and protocol exported for every command. Before starting the destination API, optionally use [re-encoding](lvface.md#migrate-an-arcface-gallery) from any other supported gallery. The migration requires matching upload keys and an unused destination. Retain the previous gallery for rollback and account for subsequent deletions independently.

## Checks on 16 December 2026

The Apple M1 Pro ran both networks in FP32 with CPU inference fallback disabled. The reference LVFace-B flip path matched ByteDance's PyTorch backbone and OpenCV alignment on all 16 [synthetic images](../backend/tests/fixtures/synthetic/). The largest observed difference in aligned pixels and normalized descriptors was zero. Reloading the saved PNGs reproduced the same embeddings.

Four synthetic rows each provided one reference plus three distinct probes. The controlled comparison held the five landmarks and alignment fixed and varied only reflection and aggregation. Each cell is a cosine, not a probability.

| Row | Single, weakest frame | Flip, weakest frame | Single, pooled | Flip, pooled |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.4391 | 0.5949 | 0.5904 | 0.7203 |
| 2 | 0.5170 | 0.5769 | 0.6969 | 0.7206 |
| 3 | 0.4256 | 0.5984 | 0.5873 | 0.7469 |
| 4 | 0.4901 | 0.5690 | 0.6381 | 0.7000 |

The highest different-row score with flip rose from 0.1359 to 0.1792 under pooling. Larger scores alone do not establish better recognition. Comparing the 12 same-row probes against original floating-point enrollments and then their legacy JPEG copies gave median LVFace-B cosines of 0.523 and 0.440 respectively. ArcFace gave 0.760 and 0.760. These small regression checks cannot calibrate an operating threshold.

### Pose and cutoff checks

With 6DRepNet enabled on the same M1 Pro, all 16 synthetic fixtures passed the angle checks. Maximum absolute yaw was 9.21° and maximum absolute pitch was 9.18°. These are near-frontal fixtures. They cannot validate a cutoff for large angles. Analytic rotation tests cover both signs, boundaries, invalid outputs and independent rejection of a face within a batch.

The following comparison used the first image of each row as the reference and each of the remaining three as a separate query. Both encoders used their flip protocols. The 36 other-row scores are individual frame comparisons, not independent identification attempts.

| Encoder | Median of 12 same-row scores | Lowest same-row score | Highest other-row score | Lowest inter-frame score |
| --- | ---: | ---: | ---: | ---: |
| LVFace-B | 0.5993 | 0.5690 | 0.1826 | 0.5376 |
| ArcFace iResNet-100 | 0.7760 | 0.6744 | 0.3105 | 0.7470 |

For each LVFace-B triplet we ran Identify once with all four rows enrolled and once with the target omitted. We held inter-frame cosine at 0.40 and the lead over the runner-up at 0.08. At cutoffs 0.35, 0.40, 0.45, 0.50 and 0.55 all four enrolled queries matched their own row. At 0.60 none matched. At every cutoff the four omitted-target queries gave two unknowns and two retries due to inconsistent leaders. Lowering the current 0.45 cutoff showed no gain on these fixtures. The sample is too small to estimate an operational false identification rate.

We timed 32 single-face calls to `Vision.live` per setting after eight warm-ups, alternating the order and synchronizing MPS around each call. All runs used the same 16 JPEGs, two measured passes, LVFace-B flip and batch size one. With pose disabled the median was 114.31 ms and p95 was 117.96 ms. With pose enabled the median was 131.26 ms and p95 was 135.74 ms. This includes decoding and embedding. Tracking, database work, transport and rendering are outside the measurement. The [RTX 4090 study](capture.md) measures a separate capture and decision path.

## Thresholds

The numbers in the setup example are experimental. ByteDance's [evaluation](https://github.com/bytedance/LVFace/blob/80bd20c8bb78e56eb708941180d800a27c396a6b/eval_ijbc.py#L450-L481) sweeps an ROC curve and reports true accept rates at chosen false accept rates. It provides no universal camera cutoff. The third-party [lvface package](https://pypi.org/project/lvface/) describes 0.35 as provisional. [FaceSort](https://myownserver.org/posts/FaceSort.en.html) uses 0.45 for automatic file sorting and 0.30–0.45 for review. Neither setting establishes a false identification rate for this pilot.

Calibrate 1:1 and open-set 1:N separately on approved captures from different sessions, including people absent from the gallery. Keep the device, reference format, gallery size and number of enrollment images fixed during each comparison. See [the validation plan](validation.md).
