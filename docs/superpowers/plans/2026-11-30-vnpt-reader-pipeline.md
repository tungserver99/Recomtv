# VNPT Reader Pipeline Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax.

**Goal:** Let the existing Batch CLI and Prepare → Retrain → Inference pipeline consume legacy MyTV and VNPT batches without changing commands or recommendation logic.

**Architecture:** Detect the batch layout once through a shared source-format helper. Preserve legacy readers and adapt VNPT Reader tables to existing canonical pandas schemas. Stamp the detected format into VNPT manifests/cache identity.

**Tech Stack:** Python, pandas, PyArrow, existing VNPT Reader, pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-vnpt-reader-pipeline-design.md` and the user-supplied Giai đoạn 3 task.

## Global Constraints

- Keep existing CLI names and arguments unchanged.
- Keep legacy reading and downstream canonical/recommendation behavior intact.
- Reuse `recsys_vnpt.vnpt_reader`; do not recreate its file parsers.
- Do not integrate `screen_behavior` for this phase; GxEp uses `include_behavior=false`.
- Do not run Python, tests, Prepare, Retrain, Inference, or model code in this session.

## Review Focus

- Partial, mixed, and unknown batch layouts fail clearly; neither reader is a silent fallback.
- All watch/content partitions are consumed; tags/content-tags/rules use the latest snapshot as legacy Prepare does.
- VNPT VOD maps to internal `clip`, and `vod_code` maps to the legacy `VOD_CODE` field.
- VNPT customer, watch, tag, content-tag, and rule readers remove reader-only provenance columns before canonicalization.
- Old READY manifests remain valid and VNPT input cannot reuse a legacy prepared cache.

### Task 1: Source format and READY manifests

**Files:** Modify `recsys_vnpt/data_sources.py`, `recsys_vnpt/batch_contracts.py`, `recsys_vnpt/batch_cli.py`; tests in `tests/test_batch_contracts.py` and `tests/test_batch_cli.py`.

**Interfaces:** `detect_data_format_from_names(names) -> str`; `detect_data_format(root) -> str`; `ReadyManifest.source_format`.

- [ ] Add tests for valid legacy/VNPT layouts and clear rejection of partial, mixed, and unknown layouts.
- [ ] Add tests that make-ready/READY records VNPT format and old READY remains legacy.
- [ ] Implement detection and format-aware required-source validation/fingerprints.

### Task 2: Canonical adapters

**Files:** Modify `recsys_vnpt/data_sources.py` and `recsys_vnpt/prepare.py`; add tests in `tests/test_vnpt_pipeline_integration.py`.

**Interfaces:** Keep `load_user_metadata`; keep `_iter_duration_chunks`; add source-format-aware content/tag/rule loaders used by `prepare_canonical_project`.

- [ ] Test normalized VNPT users and watch chunks, all content partitions/families, and latest tag/content-tag/rule partitions.
- [ ] Implement reader-to-canonical mappings while retaining the old code path.
- [ ] Include source format in canonical cache fingerprint and source manifest roles.

### Task 3: User run instructions and static review

**Files:** Update only integration docs if needed.

- [ ] Preserve all four requested Batch CLI command syntaxes.
- [ ] Provide command sequence and note that commands/tests were not executed here.
