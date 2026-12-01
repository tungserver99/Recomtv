"""Thin Docker entrypoint that supplies deployment config and batch defaults."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from recsys_vnpt import batch_cli
from recsys_vnpt.batch_contracts import BatchError, load_config


DEFAULT_CONFIG = "/app/config/batch.json"
COMMANDS = {"preflight", "prepare-data", "run-inference", "run-retrain", "qualify-hardware", "make-ready"}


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

    batch_id = batch_id or config.default_batch_id
    if command == "make-ready":
        batch_dir, options = _take_option(options, "--batch-dir")
        batch_dir = batch_dir or str(config.root("incoming_root") / batch_id)
        delegated = [command, "--batch-dir", batch_dir, "--config", config_path, *options]
    else:
        delegated = [command, "--config", config_path, "--batch-id", batch_id, *options]
    return batch_cli.main(delegated)


if __name__ == "__main__":
    raise SystemExit(main())
