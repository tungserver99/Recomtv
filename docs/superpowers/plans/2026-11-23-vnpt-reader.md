# VNPT New Data Reader Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an independent streaming reader and privacy-safe diagnostics CLI for VNPT's new source layout.

**Architecture:** A single new module owns partition discovery, zlib/Parquet iteration, table-specific column mapping, safe watch-row alignment, statistics, and CLI reporting. Existing normalization APIs remain unchanged and are reused for aliases/tag validation; focused tests use synthetic files.

**Tech Stack:** Python, pandas, zlib, csv, pathlib, PyArrow (existing Parquet dependency), pytest.

**Spec:** `docs/superpowers/specs/2026-11-23-vnpt-reader-design.md` and the user's supplied Giai đoạn 1 task.

## Global Constraints

- Do not modify the existing duration reader, Prepare Data, production CLI, cache, recommenders, Docker, PYC, Dashboard, or Scheduler.
- Do not repair `screen_behavior` rows or use that table for recommendation.
- Do not map VOD to a legacy content family without evidence.
- Do not log personal row values by default.
- Do not run Python, pytest, the reader CLI, or data-processing commands in this session.
- Preserve all existing user modifications in the workspace.

## Review Focus

- A delimiter inside either/both watch-name fields must not shift required values; test each case and ambiguous candidate rejection.
- Multiple partitions/files with independent headers must all be visited; test date/month discovery and filename agnosticism.
- `\\N`, blank values, malformed timestamps/durations, and identifiers with leading zeroes must be represented without coercing IDs; test normalization.
- Parquet rules must retain `RULE_ID` and `LIST_TAGS_ID` without combining tags or rule membership; test projected columns/types.
- Reports must contain schema/counts/reasons but no sample PII; test report serialization.

---

### Task 1: Safe streaming and watch history

**Files:** Create `recsys_vnpt/vnpt_reader.py`; create `tests/test_vnpt_reader.py`.

**Interfaces:** `read_watch_history(root, chunk_size=100_000, stats=None)` yields normalized pandas chunks. `TableStats` records source files, columns, types, row counts, rejected-row reasons, and recovered-row count. A test helper builds zlib fixtures.

- [ ] Write tests for aligned rows, delimiter in `content_name`, delimiter in `sub_content_name`, delimiters in both, ambiguous alignment, nulls, invalid date/duration, and leading-zero IDs.
- [ ] Run the focused tests to verify expected initial failures (user will run after handoff).
- [ ] Implement streaming decompression, partition/header discovery, safe candidate enumeration, validation, and duration normalization.
- [ ] Run focused tests and full suite (deferred to user by explicit instruction).

### Task 2: Remaining readers and diagnostics CLI

**Files:** Modify `recsys_vnpt/vnpt_reader.py`; modify `tests/test_vnpt_reader.py`.

**Interfaces:** Add `read_customer_info`, `read_content_info`, `read_tags`, `read_content_tags`, `read_rules`, and schema-only `inspect_screen_behavior`. Add `main(argv=None)` exposed through `python -m recsys_vnpt.vnpt_reader`.

- [ ] Test per-partition headers, multiple files/partitions, month partitions, ordinary width failures, all table mappings, Parquet rules, screen behavior non-repair, and PII-free report contents.
- [ ] Implement the generic `.deflate`/Parquet iterator and table-specific required columns/types/mappings using existing normalization contracts.
- [ ] Implement a CLI report containing schema, types, counts, source mapping, recovery and error reasons, with no preview values.
- [ ] Run focused and full tests plus the sample CLI (deferred to user by explicit instruction).

