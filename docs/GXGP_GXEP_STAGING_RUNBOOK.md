# GxGp / GxEp staging runbook

These examples use the shared scorer composition and existing batch lifecycle. Paths in the JSON files are staging placeholders; change them to the server's staging directories before use. GxGp and GxEp have separate work, delivery, and model registry paths so their bundles and outputs do not overwrite one another. They contain no local Python environment paths.

## Before running

1. Install the project dependencies in the server environment, including a CUDA build of PyTorch for GxEp and XGBoost for both presets.
2. Prepare the normal temporal artifacts using the repository's current workflow. The first `run-retrain` can start with no promoted scorer bundle; later retrains compare against the currently promoted bundle.
3. Use the checked-in config example and check free disk space. GxEp trains its configured FCN as part of `run-retrain`.
4. Stage the batch inputs under `<incoming_root>/<batch-id>/`, then write `_READY.json` last. The ready manifest must include every input file and a timezone-aware cutoff.

## GxGp

```bash
python -m recsys_vnpt.batch_cli run-retrain --config configs/batch.gxgp.staging.example.json --batch-id 2026-11-09
python -m recsys_vnpt.batch_cli preflight --config configs/batch.gxgp.staging.example.json --batch-id 2026-11-09
python -m recsys_vnpt.batch_cli run-inference --config configs/batch.gxgp.staging.example.json --batch-id 2026-11-09
python -m recsys_vnpt.batch_cli qualify-hardware --config configs/batch.gxgp.staging.example.json --batch-id 2026-11-09
```

## GxEp

Use [`GXEP_RUN.md`](GXEP_RUN.md) for the supported VNPT and legacy GxEp batch flow.

`run-retrain` evaluates the candidate and applies the existing quality gate before promotion. GxGp remains a separate preset and model registry.

## Focused evaluation commands

With temporal data already prepared, these commands exercise the same content composition in the evaluation CLI. GxEp requires a compatible FCN checkpoint and feature contract.

```bash
python -m recsys_vnpt.pipeline_cli evaluate-baseline --root data/staging/project --domain all --scoring-preset GxGp --rule-gbdt-backend xgboost --content-gbdt-backend xgboost
python -m recsys_vnpt.pipeline_cli evaluate-baseline --root data/staging/project --domain all --scoring-preset GxEp --rule-gbdt-backend xgboost --content-gbdt-backend xgboost --content-fcn-checkpoint data/staging/fcn/best_model_v2.pth --content-fcn-contract data/staging/fcn/feature_contract_v2.json --content-fcn-device cuda
```

These are server commands only. Local validation covered configuration, fusion arithmetic, mocked FCN boundaries, and artifact integrity; no training, GPU work, or large inference was run here. The default GxGp/GxEp fusion weights are configurable starting values and still need confirmation against the original benchmark artifacts before interpreting a comparison as a reproduced result.
