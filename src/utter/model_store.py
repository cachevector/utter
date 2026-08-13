from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable, Iterator

from utter.config import (
    MODEL_FILE_SIZES,
    MODEL_ID,
    MODEL_QUANTIZATION,
    MODEL_REPOSITORY,
    MODEL_REVISION,
    MODEL_SAMPLE_RATE,
    cache_root,
)
from utter.errors import ModelInstallError, ModelNotReadyError


METADATA_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ModelStatus:
    id: str
    name: str
    repository: str
    revision: str
    quantization: str
    runtime: str
    cache_location: str
    installed: bool
    complete: bool
    ready: bool
    disk_usage_bytes: int
    mlx_audio_version: str | None
    mlx_version: str | None
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["issues"] = list(self.issues)
        return result


def _package_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def paths(root: Path | None = None) -> tuple[Path, Path, Path, Path]:
    root = root or cache_root()
    final = root / "models" / MODEL_ID / MODEL_REVISION
    partial = final.with_name(f"{final.name}.partial")
    metadata = root / "metadata" / f"{MODEL_ID}.json"
    lock = root / "locks" / f"{MODEL_ID}.lock"
    return final, partial, metadata, lock


@contextmanager
def model_lock(*, exclusive: bool, root: Path | None = None) -> Iterator[None]:
    _, _, _, lock_path = paths(root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(lock_file.fileno(), operation)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def validate_snapshot(path: Path) -> tuple[str, ...]:
    issues: list[str] = []
    if not path.is_dir():
        return ("model directory is missing",)

    for relative_path, expected_size in MODEL_FILE_SIZES.items():
        file_path = path / relative_path
        if not file_path.is_file():
            issues.append(f"missing file: {relative_path}")
            continue
        actual_size = file_path.stat().st_size
        if actual_size != expected_size:
            issues.append(
                f"invalid size for {relative_path}: expected {expected_size}, got {actual_size}"
            )

    config_path = path / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            quantization = config.get("quantization") or config.get(
                "quantization_config", {}
            )
            if config.get("model_type") != "qwen3_tts":
                issues.append("config model_type is not qwen3_tts")
            if config.get("tts_model_type") != "custom_voice":
                issues.append("config tts_model_type is not custom_voice")
            if quantization.get("bits") != 8:
                issues.append("config quantization is not 8-bit")
        except (OSError, ValueError, TypeError) as error:
            issues.append(f"could not parse config.json: {error}")

    return tuple(issues)


def _read_metadata(path: Path) -> tuple[dict[str, object] | None, str | None]:
    if not path.is_file():
        return None, "ready metadata is missing"
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, f"ready metadata is invalid: {error}"

    expected = {
        "schema_version": METADATA_SCHEMA_VERSION,
        "id": MODEL_ID,
        "repository": MODEL_REPOSITORY,
        "revision": MODEL_REVISION,
        "quantization": MODEL_QUANTIZATION,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            return metadata, f"ready metadata has unexpected {key}"
    return metadata, None


def _directory_size(path: Path) -> int:
    if not path.is_dir():
        return 0
    try:
        return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
    except OSError:
        return 0


def get_model_status(root: Path | None = None, *, lock: bool = True) -> ModelStatus:
    if lock:
        with model_lock(exclusive=False, root=root):
            return get_model_status(root, lock=False)

    final, partial, metadata_path, _ = paths(root)
    installed = final.exists()
    snapshot_issues = validate_snapshot(final)
    complete = installed and not snapshot_issues
    metadata, metadata_issue = _read_metadata(metadata_path)
    issues = list(snapshot_issues)
    if metadata_issue:
        issues.append(metadata_issue)
    if partial.exists():
        issues.append("partial download is present")
    ready = complete and metadata_issue is None

    return ModelStatus(
        id=MODEL_ID,
        name="Qwen3-TTS 1.7B CustomVoice 8-bit",
        repository=MODEL_REPOSITORY,
        revision=MODEL_REVISION,
        quantization=MODEL_QUANTIZATION,
        runtime="MLX-Audio",
        cache_location=str(final),
        installed=installed,
        complete=complete,
        ready=ready,
        disk_usage_bytes=_directory_size(final),
        mlx_audio_version=(metadata or {}).get("mlx_audio_version")
        if metadata
        else _package_version("mlx-audio"),
        mlx_version=(metadata or {}).get("mlx_version")
        if metadata
        else _package_version("mlx"),
        issues=tuple(issues),
    )


def require_ready_model(root: Path | None = None) -> Path:
    status = get_model_status(root, lock=False)
    if not status.ready:
        detail = status.issues[0] if status.issues else "model is not ready"
        raise ModelNotReadyError(
            f"Qwen3-TTS model is not ready: {detail}",
            "run: utter models pull",
        )
    return Path(status.cache_location)


def _write_metadata(path: Path) -> None:
    payload = {
        "schema_version": METADATA_SCHEMA_VERSION,
        "id": MODEL_ID,
        "repository": MODEL_REPOSITORY,
        "revision": MODEL_REVISION,
        "quantization": MODEL_QUANTIZATION,
        "runtime": "MLX-Audio",
        "sample_rate": MODEL_SAMPLE_RATE,
        "installed_at": datetime.now(UTC).isoformat(),
        "mlx_audio_version": _package_version("mlx-audio"),
        "mlx_version": _package_version("mlx"),
        "huggingface_hub_version": _package_version("huggingface-hub"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(payload, temporary, indent=2, sort_keys=True)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _publish_snapshot(partial: Path, final: Path) -> None:
    final.parent.mkdir(parents=True, exist_ok=True)
    previous = final.with_name(f"{final.name}.previous")
    if previous.exists():
        shutil.rmtree(previous)
    if final.exists():
        os.replace(final, previous)
    try:
        os.replace(partial, final)
    except Exception:
        if previous.exists() and not final.exists():
            os.replace(previous, final)
        raise
    if previous.exists():
        shutil.rmtree(previous)


def pull_model(
    root: Path | None = None,
    *,
    downloader: Callable[..., str] | None = None,
) -> ModelStatus:
    with model_lock(exclusive=True, root=root):
        final, partial, metadata_path, _ = paths(root)
        existing_issues = validate_snapshot(final)
        if final.is_dir() and not existing_issues:
            _write_metadata(metadata_path)
            if partial.exists():
                shutil.rmtree(partial)
            return get_model_status(root, lock=False)

        if downloader is None:
            from huggingface_hub import snapshot_download

            downloader = snapshot_download

        partial.mkdir(parents=True, exist_ok=True)
        try:
            downloaded_path = Path(
                downloader(
                    repo_id=MODEL_REPOSITORY,
                    revision=MODEL_REVISION,
                    local_dir=partial,
                )
            )
        except Exception as error:
            raise ModelInstallError(f"model download failed: {error}") from error

        if downloaded_path.resolve() != partial.resolve():
            raise ModelInstallError(
                f"model downloader returned unexpected path: {downloaded_path}"
            )
        issues = validate_snapshot(partial)
        if issues:
            raise ModelInstallError("downloaded model is incomplete: " + "; ".join(issues))

        try:
            _publish_snapshot(partial, final)
            _write_metadata(metadata_path)
        except OSError as error:
            raise ModelInstallError(f"could not publish downloaded model: {error}") from error
        return get_model_status(root, lock=False)
