"""Docker entrypoint that maps host paths into the fixed Compose mounts."""

from __future__ import annotations

import json
import os
import posixpath
import re
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path, PurePosixPath, PureWindowsPath

from recsys_vnpt import batch_cli
from recsys_vnpt.batch_contracts import BatchError, load_config
from recsys_vnpt.data_cutoff import resolve_data_end_at


DATA_MOUNT = PurePosixPath("/app/data")
CONFIG_MOUNT = PurePosixPath("/app/configs")
COMMANDS = {
    "preflight", "prepare-data", "run-inference", "run-retrain",
    "qualify-hardware", "make-ready", "bootstrap-profile-registry",
}


def _take_option(args: list[str], option: str) -> tuple[str | None, list[str]]:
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


def _path_in_mount(
    value: str, mount: PurePosixPath, host_root_env: str, *, allow_missing: bool = False
) -> str:
    """Resolve a CLI path and require it to be inside its mounted host root."""
    def validate(mapped: PurePosixPath, *, host_path_exists: bool = False) -> str:
        candidate = Path(str(mapped))
        try:
            resolved = candidate.resolve()
            resolved.relative_to(Path(str(mount)).resolve())
        except (OSError, ValueError) as error:
            raise ValueError(f"path resolves outside the mounted directory {mount}: {value}") from error
        if not resolved.exists() and not allow_missing and not host_path_exists:
            raise ValueError(f"path does not exist in the mounted directory: {value}")
        return str(mapped)

    posix_value = PurePosixPath(value.replace("\\", "/"))
    windows_host_root = os.environ.get(host_root_env)
    if windows_host_root and re.match(r"^[A-Za-z]:[\\/]", value):
        try:
            relative = PureWindowsPath(value).relative_to(PureWindowsPath(windows_host_root))
        except ValueError:
            relative = None
        if relative is not None:
            return validate(
                mount.joinpath(*relative.parts), host_path_exists=Path(value).exists()
            )
        raise ValueError(f"path must be inside the mounted host directory {windows_host_root}: {value}")
    if windows_host_root and (Path(value).is_absolute() or posix_value.is_absolute()):
        try:
            relative = Path(value).expanduser().resolve().relative_to(Path(windows_host_root).expanduser().resolve())
        except (OSError, ValueError):
            pass
        else:
            mapped = mount.joinpath(*relative.parts)
            return validate(mapped, host_path_exists=Path(value).expanduser().exists())
    if posix_value.is_absolute():
        candidate = PurePosixPath(posixpath.normpath(str(posix_value)))
        try:
            relative = candidate.relative_to(mount)
        except ValueError as error:
            raise ValueError(f"path must be inside the mounted directory {mount}: {value}") from error
        mapped = mount / relative
    else:
        project_path = PurePosixPath("/app") / posix_value
        try:
            relative = project_path.relative_to(mount)
        except ValueError as error:
            raise ValueError(f"relative path must resolve inside {mount}: {value}") from error
        mapped = mount / relative
        if ".." in posix_value.parts:
            raise ValueError(f"relative path must stay inside {mount}: {value}")
    return validate(mapped)


def _path_option(args: list[str], option: str, mount: PurePosixPath, host_env: str) -> list[str]:
    mapped = []
    index = 0
    while index < len(args):
        item = args[index]
        if item == option and index + 1 < len(args):
            mapped.extend((item, _path_in_mount(args[index + 1], mount, host_env)))
            index += 2
        elif item.startswith(option + "="):
            mapped.append(f"{option}={_path_in_mount(item.split('=', 1)[1], mount, host_env)}")
            index += 1
        else:
            mapped.append(item)
            index += 1
    return mapped


def _config_error(message: str) -> int:
    error = BatchError("CONFIG_INVALID", message)
    print(json.dumps({"error_code": error.code, "message": error.message}), file=sys.stderr)
    return error.exit_code


def _runtime_config(config, incoming_root: str, runtime_root: str | None = None):
    """Apply per-invocation paths without writing to the mounted source config."""
    updates = {"incoming_root": incoming_root}
    if runtime_root is not None:
        updates.update(
            work_root=str(Path(runtime_root) / "work"),
            delivery_root=str(Path(runtime_root) / "delivery"),
            model_registry=str(Path(runtime_root) / "model_registry"),
        )
    else:
        updates.update(
            work_root=_path_in_mount(
                config.work_root, DATA_MOUNT, "MYTV_HOST_DATA_ROOT", allow_missing=True
            ),
            delivery_root=_path_in_mount(
                config.delivery_root, DATA_MOUNT, "MYTV_HOST_DATA_ROOT", allow_missing=True
            ),
            model_registry=_path_in_mount(
                config.model_registry, DATA_MOUNT, "MYTV_HOST_DATA_ROOT", allow_missing=True
            ),
        )
    return replace(config, **updates)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        return batch_cli.main(args or ["--help"])
    if args[0] not in COMMANDS or "-h" in args or "--help" in args:
        return batch_cli.main(args)

    command, *options = args
    config_path, options = _take_option(options, "--config")
    data_dir, options = _take_option(options, "--data-dir")
    runtime_dir, options = _take_option(options, "--runtime-dir")
    batch_id, options = _take_option(options, "--batch-id")
    data_end_at, options = _take_option(options, "--data-end-at")
    try:
        if config_path is None:
            raise ValueError("--config is required")
        if data_dir is None:
            raise ValueError("--data-dir is required")
        config_path = _path_in_mount(config_path, CONFIG_MOUNT, "MYTV_HOST_CONFIG_ROOT")
        if not Path(config_path).is_file():
            raise ValueError(f"--config must point to a file: {config_path}")
        config = load_config(config_path)
        data_dir = _path_in_mount(data_dir, DATA_MOUNT, "MYTV_HOST_DATA_ROOT")
        if not Path(data_dir).is_dir():
            raise ValueError(f"--data-dir must point to an existing directory: {data_dir}")
        batch_id = batch_id or Path(data_dir).name
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}", batch_id) is None:
            raise ValueError("--batch-id must use letters, digits, . _ + - and start with a letter or digit")
        if runtime_dir is not None:
            runtime_dir = _path_in_mount(
                runtime_dir, DATA_MOUNT, "MYTV_HOST_DATA_ROOT", allow_missing=True
            )
            Path(runtime_dir).mkdir(parents=True, exist_ok=True)

        # The Batch CLI identifies an input as incoming_root/batch_id. Use a
        # short-lived symlink so --data-dir can point directly at any mounted
        # host directory while retaining the requested logical batch id.
        link_root = Path(tempfile.mkdtemp(prefix="mytv-batch-"))
        batch_link = link_root / batch_id
        batch_link.symlink_to(Path(data_dir), target_is_directory=True)
        config = _runtime_config(config, str(link_root), runtime_dir)
        config_fd, config_name = tempfile.mkstemp(prefix="mytv-config-", suffix=".json")
        os.close(config_fd)
        temporary_config = Path(config_name)
        temporary_config.write_text(json.dumps(asdict(config)), encoding="utf-8")
        effective_config_path = str(temporary_config)

        if command == "make-ready":
            requested_cutoff = data_end_at if data_end_at is not None else config.data_end_at
            cutoff_source = "cli" if data_end_at is not None else "config" if config.data_end_at else None
            if requested_cutoff is None and (Path(data_dir) / "watch_history_v2").is_dir():
                requested_cutoff, cutoff_source = resolve_data_end_at(data_dir)
            delegated = [
                command,
                "--batch-dir",
                str(batch_link),
                "--report-batch-dir",
                data_dir,
                "--allow-batch-id-update",
                *options,
            ]
            if requested_cutoff is not None:
                delegated.extend(("--data-end-at", requested_cutoff))
                delegated.extend(("--data-end-at-source", cutoff_source or "config"))
            return batch_cli.main(delegated)

        model_path, options = _take_option(options, "--model-path")
        if model_path is not None:
            if not PurePosixPath(model_path.replace("\\", "/")).is_absolute() and not model_path.startswith(("./data/", "data/")):
                model_path = str(Path(runtime_dir) / model_path)
            model_path = _path_in_mount(model_path, DATA_MOUNT, "MYTV_HOST_DATA_ROOT")
            options.extend(("--model-path", model_path))
        source_config, options = _take_option(options, "--source-config")
        if source_config is not None:
            source_config = _path_in_mount(
                source_config, CONFIG_MOUNT, "MYTV_HOST_CONFIG_ROOT"
            )
            options.extend(("--source-config", source_config))
        delegated = [command, "--config", effective_config_path, "--batch-id", batch_id]
        if data_end_at is not None:
            delegated.extend(("--data-end-at", data_end_at))
        delegated.extend(options)
        return batch_cli.main(delegated)
    except (BatchError, OSError, ValueError) as error:
        return _config_error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
