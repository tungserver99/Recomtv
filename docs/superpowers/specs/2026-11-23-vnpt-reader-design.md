# VNPT New Data Reader — Design

## Intent and scope

Add an independent, reusable reader for the extracted VNPT `data/data_new/` layout. It reads the eight requested tables, validates source schemas, preserves source metadata, safely recovers watch-history rows whose two name fields contain `|`, and produces a privacy-safe JSON diagnostics report.

## Goals

- Stream zlib-compressed UTF-8 pipe-delimited data and Parquet across any date/month partitions and data filenames.
- Map data by each partition's `_header.csv`; retain identifiers as strings and convert `\\N` consistently to null.
- Accept a malformed-width watch row only when every valid alignment agrees on all Recomtv-required and currently used optional fields.
- Reuse existing metadata aliases, required-column definitions, and canonical tag normalization where appropriate.
- Provide a standalone module CLI and focused unit tests without changing the existing reader or production pipeline.

## Non-goals

No conversion of old MyTV data, pipeline integration, behavior-based recommendations, deduplication/snapshot policy, training, inference, or Docker/PYC/dashboard/scheduler changes.

## Approaches

1. Extend existing readers and pipeline — rejected because this phase must leave their behavior untouched.
2. Add a separate `recsys_vnpt.vnpt_reader` module with public table readers, a shared streaming format layer, row-level schema statistics, CLI, and focused tests — selected for isolation and future integration.
3. Build a general ingestion framework — rejected as unnecessary scope and complexity.

## Key design decisions

- Only `content_name` and `sub_content_name` may absorb extra pipe tokens in `watch_history_v2`; enumerate all distributions and accept only unanimous important-field results.
- Invalid rows are counted with line number and reason only; no row values, usernames, IDs, or previews are written to the default report.
- Content-family output records the source family (`movie`, `music`, or `vod`); VOD is not translated to a legacy family until a mapping is evidenced.
- `screen_behavior` is schema/width-inspected only; no repair or recommendation use.
- Reader functions return chunks/iterators and preserve partition/file source metadata; they do not merge or deduplicate.
- Tests and sample-data CLI are authored but are not run in this session per the user's instruction.

## Constraints and open implementation choices

- Keep changes additive; existing working tree edits belong to the user and must remain untouched.
- Use the repository's existing pandas/PyArrow/zlib stack; add no dependency.
- User runs the CLI and unit tests in the `topmost` conda environment.
