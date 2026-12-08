"""Production entry points.

    python -m recsys_vnpt.batch_cli preflight        --config CFG --batch-id ID
    python -m recsys_vnpt.batch_cli prepare-data     --config CFG --batch-id ID
    python -m recsys_vnpt.batch_cli run-inference    --config CFG --batch-id ID
    python -m recsys_vnpt.batch_cli run-retrain      --config CFG --batch-id ID
    python -m recsys_vnpt.batch_cli qualify-hardware --config CFG --batch-id ID
    python -m recsys_vnpt.batch_cli make-ready       --batch-dir DIR

Success prints one JSON document on stdout and exits 0. A failure prints
``{"error_code": ..., "message": ...}`` on stderr and exits with the code listed
in ``batch_contracts.EXIT_CODES``; progress goes to stderr as JSON lines.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
import uuid
from pathlib import Path

from recsys_vnpt.batch_contracts import BatchError, load_and_validate_ready, load_config, write_ready_manifest


def _preflight(config, batch_id: str) -> dict:
    """Checks with no side effects: the input verifies and a model is servable."""
    from recsys_vnpt.batch_runner import _check_batch_id, _promoted, _validate_input
    from recsys_vnpt.prepared_dataset import load_prepared_dataset

    _check_batch_id(batch_id)
    manifest = _validate_input(config, batch_id)
    prepared = load_prepared_dataset(config, manifest)
    _, bundle = _promoted(config)
    return {
        "batch_id": batch_id,
        "input_fingerprint": manifest.fingerprint,
        "input_fingerprint_mode": manifest.fingerprint_mode,
        "source_format": manifest.source_format,
        "batch_started_at": manifest.batch_started_at.isoformat(),
        "files": len(manifest.files),
        "prepared_dataset": str(prepared.manifest_path),
        **bundle,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "prepare-data", "run-inference", "run-retrain", "qualify-hardware"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--batch-id", required=True)
        if name in {"prepare-data", "run-inference", "run-retrain"}:
            command.add_argument("--data-end-at", help="Optional ISO cutoff, e.g. 2025-02-15T23:59:59+07:00")
        if name in {"run-inference", "run-retrain"}:
            command.add_argument("--run-id", help="Reuse an earlier run ID for an idempotent retry")
        if name == "run-inference":
            command.add_argument("--model-path", help="Use this verified model bundle directory instead of the promoted model")
    bootstrap = commands.add_parser("bootstrap-profile-registry", help="copy a durable profile mapping from an existing prepared snapshot")
    bootstrap.add_argument("--config", required=True, help="target flexible config")
    bootstrap.add_argument("--source-config", required=True, help="config of the existing prepared snapshot")
    bootstrap.add_argument("--batch-id", required=True)
    ready = commands.add_parser("make-ready", help="hash a finished input batch and write _READY.json")
    ready.add_argument("--batch-dir", required=True)
    ready.add_argument("--report-batch-dir", help=argparse.SUPPRESS)
    ready.add_argument("--data-end-at", help="Optional ISO cutoff to persist in _READY.json")
    ready.add_argument("--data-end-at-source", help=argparse.SUPPRESS)
    ready.add_argument("--allow-batch-id-update", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    active_run_id: str | None = None

    try:
        if args.command == "make-ready":
            path = write_ready_manifest(
                args.batch_dir,
                data_end_at=args.data_end_at,
                data_end_at_source=args.data_end_at_source,
                allow_batch_id_update=args.allow_batch_id_update,
            )
            # Validate the manifest and file metadata without rereading every
            # input's contents after it has just been written.
            manifest = load_and_validate_ready(
                Path(args.batch_dir), Path(args.batch_dir).name, verify_checksums=False
            )
            result = {
                "ready": str(Path(args.report_batch_dir) / path.name) if args.report_batch_dir else str(path),
                "batch_started_at": manifest.batch_started_at.isoformat(),
                "input_fingerprint": manifest.fingerprint,
                "fingerprint_mode": manifest.fingerprint_mode,
                "source_format": manifest.source_format,
                "data_end_at": manifest.data_end_at,
                "data_end_at_source": manifest.data_end_at_source,
                "files": len(manifest.files),
            }
        else:
            from recsys_vnpt import batch_runner

            config = load_config(args.config)
            if args.command == "bootstrap-profile-registry":
                source_config = load_config(args.source_config)
                result = batch_runner.bootstrap_profile_registry(config, source_config, args.batch_id)
                print(json.dumps(result, indent=2, sort_keys=True, default=str))
                return 0
            requested_end_at = getattr(args, "data_end_at", None)
            if requested_end_at is not None:
                from recsys_vnpt.canonical import normalize_data_end_at
                normalize_data_end_at(requested_end_at)
            if args.command in {"run-inference", "run-retrain"}:
                active_run_id = args.run_id or uuid.uuid4().hex
                if args.command == "run-inference":
                    result = batch_runner.run_inference_batch(
                        config,
                        args.batch_id,
                        requested_end_at,
                        run_id=active_run_id,
                        model_path=args.model_path,
                    )
                else:
                    result = batch_runner.run_retrain_batch(
                        config, args.batch_id, requested_end_at, run_id=active_run_id
                    )
            else:
                if requested_end_at is not None:
                    config = replace(config, data_end_at=requested_end_at)
                def _prepare_data(cfg, batch):
                    if requested_end_at is None:
                        return batch_runner.run_prepare_data_batch(cfg, batch)
                    return batch_runner.run_prepare_data_batch(cfg, batch, requested_end_at)

                result = {
                    "preflight": _preflight,
                    "prepare-data": _prepare_data,
                    "qualify-hardware": batch_runner.qualify_hardware,
                }[args.command](config, args.batch_id)
    except BatchError as error:
        payload = {"error_code": error.code, "message": error.message}
        if active_run_id:
            payload["run_id"] = active_run_id
        print(json.dumps(payload), file=sys.stderr)
        return error.exit_code
    except ValueError as error:
        payload = {"error_code": "CONFIG_INVALID", "message": str(error)}
        if active_run_id:
            payload["run_id"] = active_run_id
        print(json.dumps(payload), file=sys.stderr)
        return 14
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    if args.command == "qualify-hardware" and result.get("verdict") not in (None, "pass"):
        return 31
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
