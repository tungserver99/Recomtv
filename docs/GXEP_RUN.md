# GxEp run guide

Run every command from the repository root. Paths in both configs are relative to that root.

## Data layout

Place each completed batch under `data/<batch-id>/`. VNPT batches use these tables:
`watch_history_v2/`, `it_customer_info/`, `vmp_content_movie_info_updated/`,
`vmp_content_music_info_updated/`, `vmp_content_vod_info_updated/`, `tag_definitions/`,
`content_tags/`, and `recommend_rule_full_info/`. The legacy MyTV layout remains supported as a backup.

For the VNPT test batch, use `data/data_new_test/`. For a production batch, use `data/data_new/`.
Run Make Ready only after all input files have finished arriving.

## Configs

- Test: `configs/gxep-test.json`; uses `data/gxep_batch_test/` for work, delivery, and models.
- Production example: `configs/gxep-production.json`; uses `data/gxep_batch/`.

Each is an independent JSON config passed through `--config`. Optional settings such as `device`,
`inference_history_days`, `fcn_epochs`, and `workers` remain supported. GxEp is selected with
`"combination": "GxEp"`.

## Run the legacy test batch

```bash
python -m recsys_vnpt.batch_cli make-ready --batch-dir data/data_new_test
python -m recsys_vnpt.batch_cli prepare-data --config configs/gxep-test.json --batch-id data_new_test
python -m recsys_vnpt.batch_cli run-retrain --config configs/gxep-test.json --batch-id data_new_test
python -m recsys_vnpt.batch_cli run-inference --config configs/gxep-test.json --batch-id data_new_test
```

For production, run the same four commands with `configs/gxep-production.json` and the completed
production batch ID (for example `data_new`). Retrain performs evaluation, the existing quality gate,
and promotion. Inference can be run separately whenever a promoted model is available.

## Artifacts and reruns

Prepared canonical and temporal data is stored under the configured `work_root`. Promoted model
bundles are stored under `model_registry`; recommendation delivery generations are stored under
`delivery_root`. Each run reports the concrete manifest or output paths and step timings.

When a new batch is copied in, run Make Ready again after the copy is complete, then run Prepare Data.
READY is refreshed from file path, size, and modification time metadata. An unchanged input and
prepare config reuse the existing Prepared Dataset; changed input metadata selects a new cache key.
No converter is run by Prepare Data.

## Run the independent recent VNPT test

Use `configs/batch.gxep.flex.test.json` for an isolated recent-history run. The legacy
temporal layout has three Train windows, Validation, and Test. With
`time_train=72`, `time_valid=24`, and `time_test=24`, the four pre-Test windows
cover 10 days. Prepare reads a configured 30-day recent history for warm-up.
Set the same explicit cutoff on each command.
`run-retrain` performs the Quality Gate and promotion, and `run-inference` publishes
the client files.

```bash
python -m recsys_vnpt.batch_cli make-ready --batch-dir data/data_new_test
python -m recsys_vnpt.batch_cli prepare-data --config configs/batch.gxep.flex.test.json --batch-id data_new_test --data-end-at "2025-02-20T23:59:10+07:00"
python -m recsys_vnpt.batch_cli run-retrain --config configs/batch.gxep.flex.test.json --batch-id data_new_test --data-end-at "2025-02-20T23:59:10+07:00"
python -m recsys_vnpt.batch_cli run-inference --config configs/batch.gxep.flex.test.json --batch-id data_new_test --data-end-at "2025-02-20T23:59:10+07:00"
```

For a new source batch, replace the cutoff with the final event timestamp you want
to evaluate. Keep it identical for Prepare, Retrain, and Inference.

## Production demo with configurable five-window training

`configs/batch.gxep.production.demo.json` is isolated under
`data/gxep_production_demo/`. It uses `time_train=72`, `time_valid=72`, and
`time_test=24`; the temporal windows span 312 hours and remain the usual
`train_1`, `train_2`, `train_3`, `validation`, `test` sequence. The unchanged
`pop_30d_log` feature needs up to 720 hours of prior warm-up before the earliest
Train cutoff, so this demo explicitly requests 720 warm-up hours. Prepare thus
selects 1032 event-time hours, plus the configured one-day partition safety pad;
the exact event-time filter still enforces the requested interval.

```bash
python -m recsys_vnpt.batch_cli prepare-data --config configs/batch.gxep.production.demo.json --batch-id data_new_test --data-end-at "2025-02-20T23:59:10+07:00"
python -m recsys_vnpt.batch_cli run-retrain --config configs/batch.gxep.production.demo.json --batch-id data_new_test --data-end-at "2025-02-20T23:59:10+07:00"
python -m recsys_vnpt.batch_cli run-inference --config configs/batch.gxep.production.demo.json --batch-id data_new_test --data-end-at "2025-02-20T23:59:10+07:00"
```

`run-retrain` runs evaluation, Quality Gate, and promotion. Change the three
window values in the demo config to resize the temporal span; the Prepare horizon
is derived from those values and the explicit warm-up setting.
