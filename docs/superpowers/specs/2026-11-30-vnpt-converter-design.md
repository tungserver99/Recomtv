# VNPT Old-to-New Converter — Design

## Intent

Create a standalone converter from the existing `data/data/` MyTV sources to the extracted VNPT schema under `data/data_new_test/`, keeping `data/data/` and `data/data_new/` read-only. The converter must preserve values, stream large files, report every unmapped/invalid category, and write the target file formats. Full output verification is deferred to a later step.

## Approaches

1. Add conversion to Prepare Data — rejected because this is an isolated phase and must not change production behavior.
2. Add `recsys_vnpt.vnpt_converter` using template headers/schema, streamed source readers, a temporary output tree, explicit date/config inputs, and a conversion report — selected.
3. Materialize all sources into DataFrames and reshape — rejected because the existing watch data is multi-gigabyte.

## Scope and constraints

- Convert watch history, customer metadata, catalog snapshots, tags, content-tag mappings, and rule metadata. Do not convert behavior.
- Derive watch partitions from source `create_date`; catalog/tag partitions from source snapshot dates; customer month from `time_month` when present, otherwise from the template's `it_customer_info/data_month=YYYYMM` partition (optional `--customer-month` override); infer the rule table's output partition from the latest `data_date` found among converted legacy data, with optional `--snapshot-date` override.
- Use the template `_header.csv` and Parquet schema as the output contract. Direct same-name/case-only mappings are automatic; semantic aliases require an explicit, documented mapping.
- The existing code defines movie/clip/music and inspected source examples show type IDs 2/6/3. The user confirmed legacy clip maps to VNPT VOD; preserve type_id and VOD_CODE and record this basis in the report.
- Current Prepare Data chooses the latest Tags and Content-tags JSON files; follow that exact snapshot selection. Content catalog snapshots are all individually retained (excluding `overall_content` and unsupported families), with no deduplication.
- Write only into a temporary sibling of the requested output root. Publish after conversion finishes. Fail if destination exists unless `--overwrite` is passed.
- Tests are authored but not executed in this session, per the user's persistent instruction.

## Validation and report

The report contains counts, table mappings, source-to-target field maps, null/unmapped fields, partitions/files, and redacted issues. It does not contain row previews or personal data. The converter does not read the generated output back or compare row digests.
