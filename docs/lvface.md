# LVFace-B for the webcam pilot

The original measurements and commands on this page use `FACE_PROTOCOL=legacy`. See [reference preprocessing](recognition-protocols.md) for the single-view and flip configurations, gallery migration, and video pooling checks.

The pilot can use [ByteDance's pretrained LVFace-B](https://huggingface.co/bytedance-research/LVFace/blob/b12702ab1f5c721748e054a66dc90e1edd1f0724/LVFace-B_Glint360K/LVFace-B_Glint360K.pt) without training. Enrollment runs the fixed encoder once per approved reference image. Adding a person stores new vectors and leaves the model unchanged.

RetinaFace R50 still detects faces and returns five landmarks. We align each face to 112 × 112 RGB and scale the pixels to [−1, 1]. LVFace-B uses 9 × 9 patches with stride 9 and no padding. The 144 tokens pass through 24 transformer blocks with eight attention heads and width 512. The projection head reads all tokens in spatial order and produces a 512-dimensional vector. We L2-normalize the result before exact cosine search. For multiple faces, the backend batches the usable crops and applies the decision policy separately to each track.

The [paper](https://arxiv.org/abs/2501.13420) describes the training method. This experiment uses the released Glint360K checkpoint and the [ViT-B configuration](https://github.com/bytedance/LVFace/blob/80bd20c8bb78e56eb708941180d800a27c396a6b/backbones/__init__.py). The [inference implementation](../backend/face_search/networks.py) keeps the training mask token for strict loading, omits training-time masking and stochastic depth, and uses PyTorch scaled dot product attention in FP32. The service loads the pinned weights offline and uses the local PyTorch modules.

| Item | Value |
| --- | --- |
| Encoder selection | `FACE_ENCODER=lvface-b` |
| Pipeline ID | `retina-r50-lvface-b-glint360k-v1` |
| Checkpoint | `LVFace-B_Glint360K.pt`, 455,445,494 bytes |
| SHA-256 | `143ded01bf5794aafff91fcd1e3f3408bfbf6b890fc8482274f1c97a82fa7542` |

The [model card](https://huggingface.co/bytedance-research/LVFace) carries an MIT tag. The [upstream README](https://github.com/bytedance/LVFace#license) expressly describes the downloaded models as limited to non-commercial research. We use that restriction for the trial. The [code notice](../backend/NOTICE-networks.md) is separate. Resolve weight permissions with the publisher before any commercial use.

## What we measured

On 15 December 2026 we ran both checkpoints sequentially on an Apple M1 Pro with PyTorch 2.11.0, FP32 and MPS fallback disabled. The benchmark used the same [16 synthetic photos](../backend/tests/fixtures/synthetic/) for both encoders, eight warm-ups per input type and three repeats. Each repeat processed 20 single enrollments and 40 three-frame probes. Values are per-run percentiles in milliseconds, synchronized from JPEG decode through normalized vectors. Enrollment also includes portrait encoding. The timer excludes capture, HTTP, database access, matching and rendering.

| Encoder | One photo p50 | Three frames p50 | Three frames p95 |
| --- | --- | --- | --- |
| [LVFace-B](results/lvface-b-comparison-mps.json) | 98.2 / 95.7 / 96.2 | 214.7 / 214.6 / 214.9 | 219.1 / 222.3 / 225.0 |
| [ArcFace iResNet-100](results/arcface-comparison-mps.json) | 110.6 / 110.5 / 109.7 | 222.8 / 222.7 / 223.1 | 289.5 / 223.9 / 229.4 |

A separate MPS check passed each of the 16 aligned crops to both our implementation and the [upstream backbone](https://github.com/bytedance/LVFace/blob/80bd20c8bb78e56eb708941180d800a27c396a6b/backbones/vit.py) with the same weights. The largest absolute difference in raw output was zero. The smallest computed cosine was 0.99999988. We used the upstream `vit_b_dp005_mask_005` configuration in evaluation mode with timm 1.0.22 for this check only. See the [RTX 4090 timings](capture.md) for the flip pipeline with pose checks.

Both encoders ranked all four synthetic subjects first against the four references. The smallest same-row score was 0.3992 with LVFace-B and 0.6606 with ArcFace. The largest different-row score was 0.1355 and 0.2652 respectively. Each score uses the weakest of the three frames. The table shows the actual LVFace-B API decisions with one reference per person, the same experimental settings as the baseline, and the matching profile claimed for Verify.

| Fixture row | Top search score | Identify | Verify |
| --- | ---: | --- | --- |
| 1 | 0.41446 | Unknown | No match |
| 2 | 0.51874 | Match | Face match |
| 3 | 0.39923 | Unknown | No match |
| 4 | 0.50407 | Match | Face match |

Search admitted candidates at 0.35. Identify required at least 0.45 and a 0.08 gap over the runner-up in every usable frame. Verify required 0.45. The first and third probes therefore ranked correctly but failed both stricter checks. All four cyclic wrong-profile claims returned no match. These generated images cannot establish biometric accuracy or justify a threshold change.

In a separate Chromium check, a 960 × 540 virtual camera showed two fictional adults. Only one had an enrolled profile. After two pending frames, all 33 following replies placed the name and Unknown on the correct mirrored faces. The browser received 5.24 updates per second over this short run. The test included a desktop-to-mobile resize. No physical webcam was tested.

## Run the experiment

Use a new database. Re-enroll approved reference images or [re-encode the stored portraits](#migrate-an-arcface-gallery) to generate LVFace-B vectors. ArcFace and LVFace-B occupy different embedding spaces even though both have 512 coordinates. The service checks the selected manifest and gallery ID. A policy for another pipeline or device leaves matching unavailable. The UI displays **LVFace-B · Vision Transformer** after sign-in.

From the repository root, create the ignored `.env` once using the [setup instructions](running-cuda.md#configure-secrets-and-artifacts). The commands below assume a fresh Compose project with the pilot ports free. Stop any previous demo occupying those ports first. Keep the variables in this terminal for every step.

```sh
export FACE_DEVICE=mps   # Use cuda:0 on the NVIDIA host
export PYTORCH_ENABLE_MPS_FALLBACK=0 FACE_ENCODER=lvface-b
export FACE_BUNDLE_DIR=./.local/lvface COMPOSE_PROJECT_NAME=face-search-lvface
mkdir -p "$FACE_BUNDLE_DIR/policies"
(
  set -e
  cd backend
  uv run --locked python ../scripts/prepare_models.py --device "$FACE_DEVICE" \
    --output ../.local/lvface/models --research-only
  uv run --locked python -m face_search.calibration experimental \
    --output ../.local/lvface/policies/policy.json --policy-id "lvface-b-$FACE_DEVICE-trial" \
    --runtime "$FACE_DEVICE" --rho 0.40 --search-tau 0.35 --identify-tau 0.45 \
    --identify-single-tau 0.50 --identify-delta 0.08 --verify-tau 0.45
)
docker compose up -d --wait db
```

Run these migrations **once on the new project only**. The [optional migration](../backend/migrations/optional/lvface_b.sql) rejects a previously used gallery. Stop if any command fails.

```sh
(
  set -e
  for migration in 001_gallery.sql optional/lvface_b.sql 002_runtime.psql
  do
    docker compose exec -T db psql -X --set=ON_ERROR_STOP=1 \
      --username face_search --dbname face_search < "backend/migrations/$migration"
  done
)
```

For CUDA, run `docker compose --profile cuda up --build -d --wait backend`. For MPS, run the following in the same terminal.

```sh
(
  set -ea
  . ./.env
  set +a
  export FACE_DATABASE_URL="postgresql://face_runtime:${FACE_DB_PASSWORD}@127.0.0.1:55432/face_search"
  export FACE_MODELS="$PWD/$FACE_BUNDLE_DIR/models"
  export FACE_POLICY="$PWD/$FACE_BUNDLE_DIR/policies/policy.json"
  cd backend
  uv run --locked uvicorn face_search.main:app --host 127.0.0.1 --port 8100 \
    --workers 1 --no-access-log --ws-max-size 1048576 --ws-max-queue 1
)
```

In a second terminal, run `cd ui && npm ci && npm run dev`. Open [the camera UI](http://localhost:5173), sign in and use **Add photos**. For subsequent starts, reuse the existing model bundle, policy and database. To return to ArcFace, stop the trial API, run `docker compose --profile cuda down` with the trial project selected, and start the [baseline](running-cuda.md) in a fresh shell with its original database, weights and policy. Both galleries stay separate.

## Migrate an ArcFace gallery

Run the [migration command](../backend/face_search/reembed.py) after initializing a fresh LVFace-B database and before accepting enrollments there. Both databases must be reachable at different addresses or through separate schemas. Keep the source API stopped during the switch. The command reads the stored 112 × 112 JPEG portraits directly. They are already aligned and have undergone JPEG compression, so the new vectors can differ from a fresh enrollment using the original uploads.

Use the destination server environment, including `FACE_ENCODER=lvface-b`, `FACE_DEVICE`, `FACE_MODELS`, `FACE_DATABASE_URL`, `FACE_TOKEN` and `FACE_MAC_KEY`. Supply the original ArcFace database connection and upload key through `FACE_SOURCE_DATABASE_URL` and `FACE_SOURCE_MAC_KEY` in the migration shell only. Keep credentials out of Git and command arguments. The destination must use the original upload key to preserve duplicate checks and request retries. The command checks the two configured keys and leaves both environments unchanged.

From `backend/`, run a read-only check first. It loads the pinned LVFace-B weights and compares each GPU embedding with its batched result.

```sh
uv run --locked python -m face_search.reembed
```

After checking the counts, run `uv run --locked python -m face_search.reembed --apply`. This repeats the checks, locks the gallery rows, and stops if the source changed during encoding or the target has already been used. It preserves active profile and photo IDs, consent, original expiration dates and valid retry records. It verifies the destination metadata and vectors before committing the whole copy. The source stays intact.

Start the LVFace-B API and verify the profile count in **Photo gallery**. A later deletion in one gallery does not propagate to the other. Account for deletions and expiry before any rollback.

## Reproduce the comparison

With both bundles prepared, run the following from the repository root for each encoder. The benchmark has no database dependency.

```sh
(
  set -e
  cd backend
  export PYTORCH_ENABLE_MPS_FALLBACK=0
  for encoder in lvface-b arcface
  do
    models=../.local/models
    if [ "$encoder" = lvface-b ]; then models=../.local/lvface/models; fi
    FACE_ENCODER="$encoder" uv run --locked python -m face_search.benchmark_vision \
      --device mps --models "$models" --fixtures tests/fixtures/synthetic \
      --warmup 8 --registration-attempts 20 --webcam-attempts 40 --repetitions 3
  done
)
```

Before considering fine-tuning, compare one reference with several varied references per participant using authorized captures from separate visits. Include visitors outside the gallery. Fit the search, identification and verification thresholds separately on a calibration cohort, then evaluate on held-out participants. Use the [evaluation plan](validation.md) to decide whether the remaining errors warrant training.
