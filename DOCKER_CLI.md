# Docker Compose Batch CLI

The image contains compiled `.pyc` application code. Configurations remain on
the host under `./configs`, mounted read-only; raw input and configured runtime
storage remain on the host under `./data`.

Build is independent of input and config paths:

```bash
docker compose build
```

Only `--config` and `--data-dir` are required for Docker Batch CLI commands.
Paths may be relative to the project directory or absolute host paths inside
the mounted `configs` and `data` directories. The wrapper uses a temporary
config for CLI overrides and does not change the source config.

- `--batch-id` defaults to the name of `--data-dir`.
- `--runtime-dir` defaults to `work_root`, `delivery_root`, and `model_registry`
  from the config. When supplied, those locations are grouped under that
  runtime directory.
- `--data-end-at` defaults to the latest valid
  `watch_history_v2/data_date=YYYYMMDD` directory. Its cutoff is 23:59:59 at
  UTC+07:00. Invalid partition names and dates are ignored.
- `run-inference` uses the promoted model unless `--model-path` is supplied.

The default cutoff is saved by Prepare. Retrain and inference reuse that cutoff
from the matching Prepared Dataset and do not detect a newer raw-data cutoff
or run Prepare implicitly. A different requested cutoff requires Prepare with
that cutoff first.

```bash
docker compose run --rm cli make-ready \
  --config ./configs/batch.docker.json \
  --data-dir ./data/data_new_test

docker compose run --rm cli prepare-data \
  --config ./configs/batch.docker.json \
  --data-dir ./data/data_new_test

docker compose run --rm cli run-retrain \
  --config ./configs/batch.docker.json \
  --data-dir ./data/data_new_test

docker compose run --rm cli run-inference \
  --config ./configs/batch.docker.json \
  --data-dir ./data/data_new_test
```

Explicit values remain available, for example `--batch-id snapshot`,
`--runtime-dir ./data/custom_runtime`, `--data-end-at
"2025-02-20T23:59:59+07:00"`, and `--model-path
./data/custom_runtime/work/models/<bundle-id>`. Existing Batch CLI options such
as `--run-id` are forwarded. Direct Python Batch CLI usage remains available.
