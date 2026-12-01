# VNPT Old-to-New Converter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert legacy MyTV source artifacts into a template-compatible VNPT directory. Full verification is deferred to a later step.

**Architecture:** A standalone module streams delimited, JSON, and Parquet source files into template-shaped output partitions under a temporary directory, reports row/file progress, then publishes the converted directory.

**Tech Stack:** Python, pandas, PyArrow, zlib, csv, pathlib, pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-vnpt-converter-design.md` and the user's supplied Giai đoạn 2 task.

## Global Constraints

- Treat `data/data/` and `data/data_new/` as read-only.
- Write only to `data/data_new_test/` (or an explicit output root that does not overlap inputs).
- Never infer missing business values, IDs, family assignments, or snapshot dates.
- Do not merge/deduplicate content snapshots; use the existing latest-file policy for Tags and Content-tags.
- Require explicit `--overwrite` for an existing destination.
- Do not convert `screen_behavior`, change production readers/pipeline, or run training/inference.
- Do not execute Python, tests, converter, or the data conversion in this session.

## Review Focus

- Multi-gigabyte duration inputs and delimiters/quotes in text must stream and round-trip exactly; test chunk boundaries and pipe names.
- Missing/ambiguous timestamps must not be replaced with the sample/current date; test partition errors and explicit snapshot configuration.
- IDs with leading zeroes, null markers, and empty fields must survive source → writer → reader; test exact values/digests.
- Re-running against an existing destination must fail safely without `--overwrite`; test no input mutation and stage cleanup.
- Legacy `content_clip_2` maps to `vmp_content_vod_info_updated` by explicit user confirmation; preserve type_id/VOD_CODE and assert this map in the report.

---

### Task 1: Template-driven serializers and source readers

**Files:** Create `recsys_vnpt/vnpt_converter.py`; create `tests/test_vnpt_converter.py`.

**Interfaces:** `ConversionConfig`, `ConversionReport`, template/header helpers, streaming JSON record iterator, zlib partition writer, and row digest accumulator.

- [ ] Write tests for template order, zlib CSV quoting/nulls, JSON array streaming, date/month partitions, digests, and destination guardrails.
- [ ] Run focused tests to confirm initial expected failures (deferred to the user).
- [ ] Implement testable file-format and path-safety helpers; never touch source/template paths.

### Task 2: Table mappings, conversion, and validation CLI

**Files:** Modify `recsys_vnpt/vnpt_converter.py`; modify `tests/test_vnpt_converter.py`.

**Interfaces:** `convert(config) -> ConversionReport`; CLI `python -m recsys_vnpt.vnpt_converter` with `--source-root`, `--template-root`, `--output-root`, `--report`, optional `--snapshot-date` override, `--customer-month`, `--max-rows`, and `--overwrite`. By default, the rule table partition uses the latest date partition inferred from converted legacy data.

- [ ] Test watch and metadata mapping, source snapshots, rule schema casting, nulls, no dedupe, required dates, clip-to-VOD mapping, and overwrite safety.
- [ ] Implement bounded source readers, template-based output, per-table report, and progress updates.
- [ ] Run focused tests and conversion smoke test (deferred to the user).
