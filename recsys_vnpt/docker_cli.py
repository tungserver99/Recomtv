"""Thin Docker entrypoint that supplies deployment config and batch defaults."""

from __future__ import annotations

import json
import os
import posixpath
import sys
from pathlib import Path, PurePosixPath

from recsys_vnpt import batch_cli
from recsys_vnpt.batch_contracts import BatchError, load_config


DEFAULT_CONFIG = "/app/config/batch.json"
COMMANDS = {
    "preflight",
    "prepare-data",
    "run-inference",
    "run-retrain",
    "qualify-hardware",
    "make-ready",
    "bootstrap-profile-registry",
}


def _take_option(args: list[str], option: str) -> tuple[str | None, list[str]]:
    """Remove an option and its values, retaining the last value like argparse."""
    value = None
    remaining = []
    index = 0
    while index < len(args):
        item = args[index]
        if item == option:
            if index + 1 >= len(args):
                remaining.append(item)
                index += 1
            else:
                value = args[index + 1]
                index += 2
        elif item.startswith(option + "="):
            value = item.split("=", 1)[1]
            index += 1
        else:
            remaining.append(item)
            index += 1
    return value, remaining


def _map_option_values(args: list[str], option: str, transform) -> list[str]:
    """Transform every option value without changing CLI argument order."""
    mapped: list[str] = []
    index = 0
    while index < len(args):
        item = args[index]
        if item == option and index + 1 < len(args):
            mapped.extend((item, transform(args[index + 1])))
            index += 2
        elif item.startswith(option + "="):
            mapped.append(f"{option}={transform(item.split('=', 1)[1])}")
            index += 1
        else:
            mapped.append(item)
            index += 1
    return mapped


def _runtime_root(config) -> Path | PurePosixPath:
    configured = os.environ.get("MYTV_RUNTIME_DIR_CONTAINER")
    return PurePosixPath(configured) if configured else config.root("work_root").parent


def _container_model_path(value: str, config) -> str:
    """Map runtime-relative or host-runtime paths into the mounted container root."""
    model_path = Path(value).expanduser()
    posix_model_path = PurePosixPath(value)
    runtime_root = _runtime_root(config)
    if posix_model_path.is_absolute() and not model_path.is_absolute():
        # Keep POSIX container paths intact when the wrapper is unit-tested on Windows.
        return value
    if not model_path.is_absolute() and not posix_model_path.is_absolute():
        if isinstance(runtime_root, PurePosixPath):
            mapped_text = posixpath.normpath(str(runtime_root / posix_model_path))
            mapped = PurePosixPath(mapped_text)
            try:
                mapped.relative_to(runtime_root)
            except ValueError as error:
                raise ValueError("relative --model-path must stay inside MYTV_RUNTIME_DIR") from error
            if ".." in mapped.relative_to(runtime_root).parts:
                raise ValueError("relative --model-path must stay inside MYTV_RUNTIME_DIR")
            return str(mapped)
        resolved_root = runtime_root.resolve()
        mapped = (resolved_root / model_path).resolve()
        try:
            mapped.relative_to(resolved_root)
        except ValueError as error:
            raise ValueError("relative --model-path must stay inside MYTV_RUNTIME_DIR") from error
        return str(mapped)

    host_runtime = os.environ.get("MYTV_RUNTIME_DIR_HOST")
    if host_runtime:
        host_root = Path(host_runtime).expanduser().resolve()
        try:
            relative = model_path.resolve().relative_to(host_root)
        except ValueError:
            pass
        else:
            if isinstance(runtime_root, PurePosixPath):
                return str(runtime_root.joinpath(*relative.parts))
            return str((runtime_root.resolve() / relative).resolve())
    return str(model_path)


def _config_error(message: str) -> int:
    error = BatchError("CONFIG_INVALID", message)
    print(json.dumps({"error_code": error.code, "message": error.message}), file=sys.stderr)
    return error.exit_code


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        return batch_cli.main(args or ["--help"])
    if args[0] not in COMMANDS or "-h" in args or "--help" in args:
        return batch_cli.main(args)

    command, *options = args
    config_path, options = _take_option(options, "--config")
    config_path = config_path or DEFAULT_CONFIG
    batch_id, options = _take_option(options, "--batch-id")

    try:
        config = load_config(config_path)
    except BatchError as error:
        print(json.dumps({"error_code": error.code, "message": error.message}), file=sys.stderr)
        return error.exit_code

    mounted_batch_id = os.environ.get("MYTV_BATCH_ID")
    batch_id = batch_id or mounted_batch_id or config.default_batch_id
    if mounted_batch_id and batch_id != mounted_batch_id:
        return _config_error(
            f"batch id {batch_id!r} does not match the mounted input batch {mounted_batch_id!r}"
        )

    if command == "make-ready":
        requested_batch_dir, options = _take_option(options, "--batch-dir")
        expected_batch_dir = config.root("incoming_root") / batch_id
        batch_dir = requested_batch_dir or str(expected_batch_dir)
        if requested_batch_dir and mounted_batch_id:
            if Path(requested_batch_dir).expanduser().resolve() != expected_batch_dir.resolve():
                return _config_error(
                    "--batch-dir must point to the batch mounted by MYTV_RAW_DIR and BATCH_ID"
                )
        # make-ready only accepts --batch-dir; --config is a Docker wrapper option.
        delegated = [command, "--batch-dir", batch_dir, *options]
    else:
        if command == "run-inference":
            try:
                options = _map_option_values(
                    options,
                    "--model-path",
                    lambda value: _container_model_path(value, config),
                )
            except ValueError as error:
                return _config_error(str(error))
        delegated = [command, "--config", config_path, "--batch-id", batch_id, *options]
    return batch_cli.main(delegated)


if __name__ == "__main__":
    raise SystemExit(main())
