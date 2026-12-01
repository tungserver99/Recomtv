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

## Run the test batch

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
