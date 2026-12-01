# Separated Jobs and Historical Demo Cutoff Implementation Plan

> **For agentic workers:** Implement inline in the authorized `main` workspace, task by task, using TDD.

**Goal:** Keep Prepare, Retrain and Inference independent across CLI, dashboard and scheduler, and make optional `data_end_at` enforce a historical data boundary.

**Architecture:** Reuse Batch CLI business functions. Add cutoff-aware reads from `interactions_by_date`, pass the cutoff into temporal construction and serving context, and scope inference state/publishing by unique run ID. Extend existing request/job state to record independent actions and expose controls in the existing dashboard.

**Tech Stack:** Python, pandas, Polars, Parquet, SQLite, Streamlit, pytest.

**Spec:** `D:/programming/codex/.codex/attachments/4bb906b7-2849-44ba-9aca-01a866596c34/Pasted text.txt`

## Global Constraints

- `data_end_at=None` preserves automatic/latest behavior.
- Prepare Data reads raw input and writes the one reusable prepared dataset; retrain/inference must not call Prepare.
- Historical interactions must be loaded through partition pruning and exact timestamp filtering.
- Keep model/feature/label formulas, output contract, current registry and promotion gate unchanged.
- Do not run training, inference, benchmarks, large data scans, or download weights.
- Preserve the user-approved `main` branch workflow.

## Review Focus

- A cutoff inside a day excludes later events from that selected partition; test exact timestamp boundary.
- Sessions cannot retain future events beyond the cutoff; test a session crossing the boundary.
- Temporal cache keys cannot collide across manual dates; test distinct cache roots.
- Repeated inference on the same batch creates new generations while failed attempts leave current delivery unchanged; test backend run identity and publication.
- Manual scheduler requests carry their selected action and cutoff to the shared batch functions; test queue serialization/dispatch.

## File Map

- `recsys_vnpt/canonical.py`, `prepare.py`: partition-pruned interaction reader and event rebuilding for manual cutoffs.
- `recsys_vnpt/pipeline_v2.py`, `batch_runner.py`, `serving.py`, `batch_cli.py`: cutoff propagation, cache isolation, run IDs, repeat inference.
- `production/state_store.py`, `orchestrator.py`, `scheduler.py`, `dashboard/app.py`: independent dashboard/scheduled actions and job metadata.
- `tests/test_batch_cli.py`, `test_batch_runner.py`, `test_canonical_temporal_v2.py`, production tests: focused behavior coverage.
- `docs`: CLI demo sequence and operational details.

## Tasks

### Task 1: Cutoff parsing and partition-pruned loading

Add an aware-ISO cutoff parser and a Polars reader that selects only `event_date` partitions through the cutoff date, applies `create_date <= cutoff` before collecting, and logs selected partitions and rows. Preserve the existing reader when cutoff is omitted. Test timezone/bad input and a within-day boundary using small Parquet fixtures.

### Task 2: Historical retraining artifacts

Pass `data_end_at` through retrain into the temporal builder. Build manual temporal inputs from filtered interactions, rebuild playback/session events from those inputs, fit the existing label contract logic only on cutoff-valid rows, and write temporal cache artifacts under a cutoff/config-specific sibling cache root. Keep automatic calls and current formulas intact. Test no future rows/sessions and cache separation without invoking model training.

### Task 3: Repeatable cutoff-aware inference

Pass cutoff through serving context and shard workers; constrain interaction history before popularity/recency/features and report actual `serving_cutoff`. Add unique `run_id` per invocation, per-run status/shard paths, retry idempotency for the same run ID, and unique staged generation names. Add retrain metadata for training `data_end_at`. Test no-data-read behavior with fakes and same-batch distinct run identities.

### Task 4: CLI, scheduler, dashboard actions

Expose `--data-end-at` for retrain/inference, retaining automatic as default. Add action-specific manual requests for prepare, retrain and inference, optional manual timestamp, and persist request/job metadata. Keep scheduled callbacks configurable as separate retrain/inference calls. Replace the ambiguous full-pipeline dashboard button with three independent controls; show job IDs, mode/cutoff, model/cutoff and existing output files.

### Task 5: Verification and operator commands

Run focused tests and syntax checks only. Document an exact CLI sequence for prepare once, retrain/inference at Feb 15/16, retrain at Feb 17, and inference Feb 18–20. Report any constraints that cannot be safely implemented without changing existing label semantics.

## Execution

The user explicitly authorized inline implementation. Tests are required by the attached acceptance criteria; no real training or inference will be run.
