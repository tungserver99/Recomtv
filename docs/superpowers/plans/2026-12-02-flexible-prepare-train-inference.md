# Flexible Prepare, Train and Inference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add opt-in recent watch preparation, persistent profile mappings, rolling 10-day training plus 1-day test, and inference for every known mapped profile without changing output contracts.

**Architecture:** Keep existing `full` preparation and active-profile selection as defaults. Put watch partition selection in a small helper, pass explicit configuration through batch preparation, preserve profile mappings under the configured work root, and hash all settings that affect prepared artifacts. Keep current GxEp models and output serializers.

**Tech Stack:** Python, pandas, PyArrow, pytest, JSON batch configuration.

**Spec:** `CODEX_RECOMTV_FLEXIBLE_PREPARE_TRAIN_INFERENCE.md`

## Global Constraints
- Do not change the three VNPT output formats or Quality Gate.
- Do not scan/decompress watch partitions outside the selected recent range.
- Recent mode must require a bootstrapped profile mapping and never invent IDs.
- Preserve legacy defaults and do not change scheduler behavior or GxEp architecture.
- Do not run on production VNPT data.

## Review Focus
- Partition paths without a date: include with a warning rather than silently losing rows.
- Requested cutoffs outside recent coverage: reject clearly.
- Mapping conflicts: retain established mapping and report conflicts.
- Cold profiles: mapped profile selection must not depend on recent interactions.
- Label fit timestamp: use an exclusive test-start boundary.

### Task 1: Config and watch partition selection
**Files:** `recsys_vnpt/batch_contracts.py`, new `recsys_vnpt/watch_partition_selector.py`, `tests/test_watch_partition_selector.py`.
- [ ] Test full/recent partition selection, reverse order, unknown partitions, and cutoff.
- [ ] Add validated opt-in configuration and include semantic fields in preparation/page fingerprints.
- [ ] Run focused tests.

### Task 2: Recent preparation and persistent mapping
**Files:** `recsys_vnpt/prepare.py`, `recsys_vnpt/batch_runner.py`, `recsys_vnpt/prepared_dataset.py`, `recsys_vnpt/batch_cli.py`, tests.
- [ ] Test recent mode requires registry and selects only dated files.
- [ ] Pass read plan and cutoff through CLI/runner; filter event timestamps after reading.
- [ ] Bootstrap registry on full mode and merge stable mappings on recent mode.
- [ ] Record chosen partitions, coverage, and registry snapshot in prepared manifest.

### Task 3: Mapped-all inference and rolling labels
**Files:** `recsys_vnpt/batch_runner.py`, `recsys_vnpt/pipeline_v2.py`, `recsys_vnpt/prepare.py`, tests.
- [ ] Test mapped-all selection and 72/24/24 windows with a pre-test fit cutoff.
- [ ] Implement mapped-all selection without scanning interactions for cohort selection.
- [ ] Replace legacy 20-day cutoffs only when `label_fit_policy=pre_test`.

### Task 4: Freshness metrics and runnable configs
**Files:** `recsys_vnpt/batch_runner.py`, `configs/batch.gxep.flex*.json`, tests.
- [ ] Test freshness-window counting and report fields with synthetic catalog/output data.
- [ ] Add separate full-bootstrap and recent-flex configs.
- [ ] Run focused tests and relevant repository suite; report unimplemented optional consumed policy explicitly.
