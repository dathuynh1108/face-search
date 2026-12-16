# Run the GPU pilot locally

The CUDA profile runs PostgreSQL 16 with pgvector and one FastAPI worker on a Linux amd64 NVIDIA host. Both RetinaFace and ArcFace run on the selected GPU. Use an NVIDIA driver of at least **570.124.06**, Docker Compose, and NVIDIA Container Toolkit. The backend image pins the PyTorch CUDA 12.8.1 base by digest and installs from `backend/uv.lock`. [CUDA versions and verification](research/cuda.md), [Docker GPU support](https://docs.docker.com/compose/how-tos/gpu-support/).

For the optional Vision Transformer experiment, follow the [LVFace-B setup](lvface.md) in a separate Compose project. The steps below use the default ArcFace bundle.

The backend reads [pipeline.json](../backend/config/pipeline.json) at startup. To choose a different pipeline, select `FACE_PIPELINE_CONFIG` before preparing weights, generating a policy or starting the service. Keep credentials in the environment and thresholds in the separate policy JSON. See the [configuration guide](../backend/POLICY.md#pipeline-and-threshold-files) for the LVFace-B example, Docker paths and the compatibility checks.

## Configure secrets and artifacts

From the repository root, create the ignored `.env` once. This command writes four independently generated 32-byte hex values without echoing them or replacing an existing file. Keep the database password URL-safe because Compose puts it into the backend's database URL. Postgres reads this password when it initializes a new volume.

```sh
(
  umask 077
  set -C
  printf 'POSTGRES_PASSWORD=%s\nFACE_DB_PASSWORD=%s\nFACE_TOKEN=%s\nFACE_MAC_KEY=%s\n' \
    "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" > .env
)
mkdir -p .local/models .local/policies
```

Install uv and Python 3.12 for model preparation and select the target machine below. Run these commands on the host from the repository root. Prepare weights only if the [research terms and provenance](checkpoints.md) fit the experiment. Downloads are explicit. The serving process operates offline.

```sh
export FACE_DEVICE=mps   # Use cuda:0 on an NVIDIA host
export PYTORCH_ENABLE_MPS_FALLBACK=0
(
  cd backend
  uv run --locked python ../scripts/prepare_models.py --device "$FACE_DEVICE" --research-only
  uv run --locked python -m face_search.calibration experimental \
    --output ../.local/policies/policy.json --policy-id local-fp32 --runtime "$FACE_DEVICE" \
    --rho 0.40 --search-tau 0.35 --identify-tau 0.45 --identify-single-tau 0.50 \
    --identify-delta 0.08 --verify-tau 0.45
)
```

These thresholds reproduce the fictional examples. They have no measured false-match guarantee. The policy command refuses to overwrite an existing file. Keep separate galleries and policies on each runtime until the two pass a dedicated parity study. Launch without a policy to enable enrollment alone. See [calibration](../backend/POLICY.md).

## Initialize PostgreSQL and start CUDA

```sh
docker compose up -d --wait db
docker compose exec -T db psql -X --set=ON_ERROR_STOP=1 \
  --username face_search --dbname face_search < backend/migrations/001_gallery.sql
docker compose exec -T db psql -X --set=ON_ERROR_STOP=1 \
  --username face_search --dbname face_search < backend/migrations/002_runtime.psql
```

Apply both scripts once to a new database. The second script creates a limited runtime role in this dedicated cluster. On a Mac, skip to [native MPS](#use-the-database-with-native-mps). On Linux with NVIDIA, continue here.

```sh
docker compose --profile cuda up --build -d --wait backend
curl --fail --silent --show-error http://127.0.0.1:8100/health/ready
```

The database and API are published only on `127.0.0.1:55432` and `127.0.0.1:8100`, respectively. The backend container connects to `db:5432` on the Compose network. Readiness checks database, schema, and GPU setup. With authorized enrollment photos and a policy in place, check the intended mode before exercising decisions.

Run the UI from a separate terminal with `cd ui`, `npm ci`, and `npm run dev`. Open [the local UI](http://localhost:5173) and enter the `FACE_TOKEN` from `.env` in the operator prompt. The Vite proxy sends API requests to loopback port 8100.

Use `docker compose --profile cuda down` to stop the services when finished. The named database volume retains the enrolled gallery.

## Use the database with native MPS

On Apple Silicon, run the database and migration commands above, then start the backend natively. Use a separate gallery when evaluating MPS and CUDA parity.

```sh
(
  set -a
  . ./.env
  set +a
  export FACE_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=0
  export FACE_DATABASE_URL="postgresql://face_runtime:${FACE_DB_PASSWORD}@127.0.0.1:55432/face_search"
  export FACE_MODELS="$PWD/.local/models"
  export FACE_POLICY="$PWD/.local/policies/policy.json"
  export FACE_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
  cd backend
  uv run --locked uvicorn face_search.main:app --host 127.0.0.1 --port 8100 --workers 1 --no-access-log --ws-max-size 1048576 --ws-max-queue 1
)
```

Keep that terminal open. From another terminal run `cd ui && npm ci && npm run dev`. Open [localhost:5173](http://localhost:5173) and sign in with `FACE_TOKEN` from `.env`. Confirm that **Add photos** works before starting the webcam. Stop each local process with Ctrl+C. Use `docker compose stop db` to stop the database without deleting the gallery.

## Benchmark the webcam API

Use authorized JPEGs and a separate test gallery. Each fixture specifies three frames in capture order, with paths relative to the manifest. The frames must satisfy the [webcam upload limits](api.md). For Verify or `--mode all`, provide the claimed profile's UUID from that gallery for every fixture. Search and Identify accept fixtures without `person_id`.

```json
[
  {
    "frames": ["clip-01/frame-01.jpg", "clip-01/frame-02.jpg", "clip-01/frame-03.jpg"],
    "person_id": "42f2c531-aedb-4a40-8f6a-26d2ec6c069b"
  }
]
```

Keep the manifest and images under `.local/`. With the correct policies loaded and the backend listening on loopback, run from the repository root.

```sh
cd backend
uv run --locked --env-file ../.env python -m face_search.benchmark \
  --mode all --fixtures ../.local/fixtures/manifest.json --confirm-consent \
  --requests 120 --warmup 10 --concurrency 1
```

Repeat with the same fixtures at the intended concurrent load. Request counts and warm-up counts are per mode. The runner cycles the fixtures in order, reports throughput and p50/p95/p99 client request latency, and counts outcomes, including HTTP errors, retries, and empty galleries. The `decision_request_ms` percentiles use only responses that contain a mode decision. A requested mode with zero decisions gives a nonzero exit after the report. The output omits profile IDs, scores, and raw responses. Repeated fixtures measure timing and regression behavior. [GPU profiling and accuracy evaluation](research/cuda.md) require their own traces and independent data.
