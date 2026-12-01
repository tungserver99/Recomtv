#!/usr/bin/env python3
"""Read/inspect VNPT's *extracted* sample directory (not a ZIP).

Run from the Recomtv project root:
    python inspect_vnpt_data_new.py
    python inspect_vnpt_data_new.py --root data/data_new --preview 3
    python inspect_vnpt_data_new.py --table watch_history_v2 --preview 5
    python inspect_vnpt_data_new.py --report vnpt_schema_report.json

Expected layout:
    data/data_new/<table>/data_date=YYYYMMDD/{_header.csv,000000_0.deflate,...}
    data/data_new/<table>/data_month=YYYYMM/{_header.csv,000000_0.deflate,...}
    data/data_new/recommend_rule_full_info/.../*.parquet

The supplied .deflate samples contain zlib-wrapped, UTF-8, pipe-delimited text.
This is an inspection utility, NOT a conversion script or a production reader.
Mismatched field counts are reported without silently modifying source rows.
"""
from __future__ import annotations

import argparse
import codecs
import csv
import json
from pathlib import Path
import sys
import zlib


def iter_zlib_lines(path: Path):
    """Stream zlib-compressed UTF-8 text without loading the entire file."""
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    z = zlib.decompressobj()
    pending = ""
    with path.open("rb") as fp:
        while block := fp.read(256 * 1024):
            # A block may decompress to many lines. Yield them incrementally.
            data = decoder.decode(z.decompress(block))
            pending += data
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                yield line + "\n"
        pending += decoder.decode(z.flush(), final=True)
    if not z.eof:
        raise ValueError(f"Incomplete zlib stream: {path}")
    if pending:
        yield pending


def read_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.reader(fp, delimiter="|", quotechar='"'))
    if len(rows) != 1 or not rows[0]:
        raise ValueError(f"Invalid header (expected one row): {path}")
    columns = [name.strip() for name in rows[0]]
    if len(set(columns)) != len(columns) or any(not v for v in columns):
        raise ValueError(f"Header contains empty or duplicate column names: {path}")
    return columns


def preview_record(columns: list[str], values: list[str], max_fields: int = 7) -> dict:
    result = {}
    for column, value in zip(columns[:max_fields], values[:max_fields]):
        result[column] = value[:100] + ("…" if len(value) > 100 else "")
    return result


def inspect_deflate(path: Path, root: Path, preview: int) -> dict:
    header = path.parent / "_header.csv"
    if not header.is_file():
        raise FileNotFoundError(f"_header.csv missing in partition: {path.parent}")
    columns = read_header(header)
    examples = []
    mismatches = []
    total = 0
    bad = 0
    reader = csv.reader(iter_zlib_lines(path), delimiter="|", quotechar='"')
    for row in reader:
        total += 1
        if len(row) != len(columns):
            bad += 1
            if len(mismatches) < 10:
                mismatches.append({
                    "record": total,
                    "physical_line": reader.line_num,
                    "expected_fields": len(columns),
                    "actual_fields": len(row),
                })
            continue
        if len(examples) < preview:
            examples.append(preview_record(columns, row))
    return {
        "table": path.relative_to(root).parts[0],
        "type": "zlib / pipe-delimited UTF-8 text",
        "path": str(path),
        "header_path": str(header),
        "columns": columns,
        "total_rows": total,
        "valid_width_rows": total - bad,
        "mismatched_rows": bad,
        "first_mismatches": mismatches,
        "preview": examples,
    }


def inspect_parquet(path: Path, root: Path, preview: int) -> dict:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Parquet requires pyarrow: python -m pip install pyarrow"
        ) from exc
    # ParquetFile reads metadata from disk instead of loading all rows.
    with path.open("rb") as fp:
        parquet = pq.ParquetFile(fp)
        examples = []
        if preview:
            for batch in parquet.iter_batches(batch_size=min(preview, 100)):
                for row in batch.to_pylist():
                    examples.append({
                        k: str(v)[:100] + ("…" if len(str(v)) > 100 else "")
                        for k, v in list(row.items())[:7]
                    })
                    if len(examples) >= preview:
                        break
                if len(examples) >= preview:
                    break
        return {
            "table": path.relative_to(root).parts[0],
            "type": "parquet",
            "path": str(path),
            "columns": list(parquet.schema_arrow.names),
            "column_types": {f.name: str(f.type) for f in parquet.schema_arrow},
            "total_rows": parquet.metadata.num_rows,
            "preview": examples,
        }


def inspect(root: Path, table: str | None, preview: int) -> list[dict]:
    if not root.is_dir():
        raise FileNotFoundError(
            f"Data folder not found: {root}\n"
            "Run from the project root, or pass --root with the absolute path."
        )
    tables = sorted(p for p in root.iterdir() if p.is_dir())
    if table:
        tables = [p for p in tables if p.name == table]
        if not tables:
            raise ValueError(f"Table '{table}' not found under {root}")
    results = []
    for folder in tables:
        members = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in {".deflate", ".parquet"}
        )
        if not members:
            results.append({"table": folder.name, "error": "No .deflate or .parquet files"})
        for path in members:
            try:
                if path.suffix.lower() == ".deflate":
                    result = inspect_deflate(path, root, preview)
                else:
                    result = inspect_parquet(path, root, preview)
            except (OSError, ValueError, UnicodeError, csv.Error, zlib.error, RuntimeError) as e:
                result = {"table": folder.name, "path": str(path), "error": str(e)}
            results.append(result)
            print("\n" + "=" * 72)
            print("TABLE:", folder.name)
            print("FILE:", path.relative_to(root))
            if "error" in result:
                print("ERROR:", result["error"])
                continue
            print("FORMAT:", result["type"])
            print("ROWS:", result["total_rows"])
            print(f"COLUMNS ({len(result['columns'])}):", ", ".join(result["columns"]))
            if "column_types" in result:
                print("PARQUET TYPES:", json.dumps(result["column_types"], ensure_ascii=False))
            if "mismatched_rows" in result:
                print("MISMATCHED ROWS:", result["mismatched_rows"])
                if result["first_mismatches"]:
                    print("FIRST MISMATCHES:", json.dumps(result["first_mismatches"], ensure_ascii=False))
            if result["preview"]:
                print("PREVIEW (first 7 columns):")
                for idx, example in enumerate(result["preview"], start=1):
                    print(f"  {idx}:", json.dumps(example, ensure_ascii=False, default=str))
    if not results:
        raise ValueError(f"No data table folders found under {root}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect extracted VNPT sample files")
    parser.add_argument("--root", default="data/data_new", help="Extracted dataset directory (default: data/data_new)")
    parser.add_argument("--table", default=None, help="Inspect one table, e.g. watch_history_v2")
    parser.add_argument("--preview", type=int, default=2, help="Rows to preview per data file")
    parser.add_argument("--report", default=None, help="Optional JSON report output path")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero if any row width mismatch is found")
    args = parser.parse_args()
    if args.preview < 0:
        parser.error("--preview must be >= 0")
    root = Path(args.root).expanduser().resolve()
    print("DATA ROOT:", root)
    try:
        results = inspect(root, args.table, args.preview)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    if args.report:
        report_file = Path(args.report)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps({"root": str(root), "files": results}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print("\nREPORT SAVED:", report_file)
    errors = sum("error" in item for item in results)
    anomalies = sum(item.get("mismatched_rows", 0) for item in results)
    print(f"\nSUMMARY: {len(results)} files; {errors} read errors; {anomalies} row-width mismatches")
    if anomalies:
        print("NOTE: No anomalous rows were silently repaired or assigned to columns.")
    return 1 if errors or (args.strict and anomalies) else 0


if __name__ == "__main__":
    sys.exit(main())
