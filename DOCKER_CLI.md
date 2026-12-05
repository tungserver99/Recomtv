# Docker Compose Batch CLI

The Compose service uses the existing Batch CLI. Input files, prepared data,
models, registries, and inference deliveries stay in host-mounted directories.
The image contains first-party `.pyc` bytecode, not the `.py` source files.

## Host paths and configuration

Edit `.env` (or export these values in Bash). Relative and absolute host paths
are supported:

```bash
export BATCH_ID=data
export MYTV_RAW_DIR=./data/data
export MYTV_RUNTIME_DIR=./data/gxep_docker_runtime
export MYTV_CONFIG_FILE=./configs/batch.docker.json
mkdir -p "$MYTV_RUNTIME_DIR"
```

`MYTV_RAW_DIR` is the directory containing the batch files directly. Compose
mounts it at `/app/data/$BATCH_ID`; the config's `incoming_root: "data"`
therefore resolves the same batch ID. Runtime work, Prepared Dataset, model
registry, and delivery outputs live under `MYTV_RUNTIME_DIR`. The config file
is bind-mounted read-only and can be edited without rebuilding the image.

For a different snapshot directory while keeping the same batch ID:

```bash
MYTV_RAW_DIR=./data/data_new docker compose run --rm cli make-ready \
  --batch-id "$BATCH_ID"
```

Use the same `MYTV_RAW_DIR` and `BATCH_ID` for every job in that snapshot.
Legacy input works with the existing legacy-compatible config; the flexible
`prepare_watch_mode: "recent"` policy in this demo config is for VNPT input.
Set it to `"full"` when preparing legacy input.

## Build

The default Compose service requests all NVIDIA GPUs. The host needs Docker
Compose GPU support and the NVIDIA Container Toolkit.

```bash
docker compose build
```

## Run the batch

```bash
docker compose run --rm cli make-ready \
  --batch-id "$BATCH_ID"

docker compose run --rm cli prepare-data \
  --batch-id "$BATCH_ID" \
  --data-end-at "$DATA_END_AT"

docker compose run --rm cli run-retrain \
  --batch-id "$BATCH_ID" \
  --data-end-at "$DATA_END_AT"

docker compose run --rm cli run-inference \
  --batch-id "$BATCH_ID" \
  --data-end-at "$DATA_END_AT"
```

`prepare-data` is explicit. Retrain and inference use the existing Prepared
Dataset and do not invoke Prepare automatically. If `--data-end-at` is omitted,
the Batch CLI uses its existing cutoff behavior. Inference uses the promoted
model by default.

Set a cutoff before running the commands when one is required:

```bash
export DATA_END_AT="2025-02-20T23:59:10+07:00"
```

## Optional model and profile registry

Relative model paths resolve under `MYTV_RUNTIME_DIR`; absolute host paths under
that directory are mapped into the container mount:

```bash
docker compose run --rm cli run-inference \
  --batch-id "$BATCH_ID" \
  --data-end-at "$DATA_END_AT" \
  --model-path "work/models/<bundle-id>"
```

Bootstrap the profile registry from an existing prepared snapshot by passing a
source config available in the mounted `configs` directory:

```bash
docker compose run --rm cli bootstrap-profile-registry \
  --config /app/config/batch.json \
  --source-config /app/configs/<source-config>.json \
  --batch-id "$BATCH_ID"
```

`--run-id` is forwarded unchanged for idempotent retries of retrain or
inference. The wrapper also forwards the current Batch CLI options.
