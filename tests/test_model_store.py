from __future__ import annotations

import json
from pathlib import Path

import pytest

from utter.config import (
    MODEL_ID,
    MODEL_QUANTIZATION,
    MODEL_REPOSITORY,
    MODEL_REVISION,
)
from utter.errors import ModelInstallError, ModelNotReadyError
from utter.model_store import (
    METADATA_SCHEMA_VERSION,
    get_model_status,
    paths,
    pull_model,
    require_ready_model,
    validate_snapshot,
)


@pytest.fixture
def small_manifest(monkeypatch) -> dict[str, int]:
    manifest = {
        "config.json": 128,
        "model.safetensors": 16,
        "speech_tokenizer/model.safetensors": 8,
    }
    monkeypatch.setattr("utter.model_store.MODEL_FILE_SIZES", manifest)
    return manifest


def write_snapshot(path: Path, manifest: dict[str, int]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    config = json.dumps(
        {
            "model_type": "qwen3_tts",
            "tts_model_type": "custom_voice",
            "quantization": {"bits": 8},
        }
    ).encode()
    assert len(config) <= manifest["config.json"]
    (path / "config.json").write_bytes(
        config + b" " * (manifest["config.json"] - len(config))
    )
    for relative_path, size in manifest.items():
        if relative_path == "config.json":
            continue
        file_path = path / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"x" * size)


def write_metadata(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": METADATA_SCHEMA_VERSION,
                "id": MODEL_ID,
                "repository": MODEL_REPOSITORY,
                "revision": MODEL_REVISION,
                "quantization": MODEL_QUANTIZATION,
                "mlx_audio_version": "test",
                "mlx_version": "test",
            }
        )
    )


def test_missing_model_status_is_a_successful_query(tmp_path: Path, small_manifest) -> None:
    status = get_model_status(tmp_path)

    assert status.installed is False
    assert status.complete is False
    assert status.ready is False
    assert "model directory is missing" in status.issues


def test_complete_snapshot_needs_ready_metadata(tmp_path: Path, small_manifest) -> None:
    final, _, _, _ = paths(tmp_path)
    write_snapshot(final, small_manifest)

    status = get_model_status(tmp_path)

    assert status.installed is True
    assert status.complete is True
    assert status.ready is False
    with pytest.raises(ModelNotReadyError, match="metadata"):
        require_ready_model(tmp_path)


def test_ready_snapshot_status(tmp_path: Path, small_manifest) -> None:
    final, _, metadata, _ = paths(tmp_path)
    write_snapshot(final, small_manifest)
    write_metadata(metadata)

    status = get_model_status(tmp_path)

    assert status.ready is True
    assert status.disk_usage_bytes == sum(small_manifest.values())
    assert require_ready_model(tmp_path) == final


def test_snapshot_rejects_wrong_size_and_config(tmp_path: Path, small_manifest) -> None:
    final, _, _, _ = paths(tmp_path)
    write_snapshot(final, small_manifest)
    (final / "model.safetensors").write_bytes(b"short")
    config = json.dumps({"model_type": "wrong"}).encode()
    (final / "config.json").write_bytes(
        config + b" " * (small_manifest["config.json"] - len(config))
    )

    issues = validate_snapshot(final)

    assert any("invalid size" in issue for issue in issues)
    assert "config model_type is not qwen3_tts" in issues
    assert "config tts_model_type is not custom_voice" in issues
    assert "config quantization is not 8-bit" in issues


def test_pull_downloads_to_partial_then_publishes(tmp_path: Path, small_manifest) -> None:
    final, partial, metadata, _ = paths(tmp_path)
    calls: list[dict[str, object]] = []

    def downloader(**kwargs) -> str:
        calls.append(kwargs)
        write_snapshot(Path(kwargs["local_dir"]), small_manifest)
        return str(kwargs["local_dir"])

    status = pull_model(tmp_path, downloader=downloader)

    assert status.ready is True
    assert final.is_dir()
    assert not partial.exists()
    assert metadata.is_file()
    assert calls == [
        {
            "repo_id": MODEL_REPOSITORY,
            "revision": MODEL_REVISION,
            "local_dir": partial,
        }
    ]


def test_pull_adopts_valid_existing_snapshot_without_download(
    tmp_path: Path, small_manifest
) -> None:
    final, _, metadata, _ = paths(tmp_path)
    write_snapshot(final, small_manifest)

    def downloader(**kwargs) -> str:
        raise AssertionError("downloader should not be called")

    status = pull_model(tmp_path, downloader=downloader)

    assert status.ready is True
    assert metadata.is_file()


def test_failed_download_preserves_partial_state(tmp_path: Path, small_manifest) -> None:
    _, partial, _, _ = paths(tmp_path)

    def downloader(**kwargs) -> str:
        Path(kwargs["local_dir"]).joinpath("resume-marker").write_text("partial")
        raise RuntimeError("network unavailable")

    with pytest.raises(ModelInstallError, match="network unavailable"):
        pull_model(tmp_path, downloader=downloader)

    assert partial.joinpath("resume-marker").is_file()
    status = get_model_status(tmp_path)
    assert "partial download is present" in status.issues


def test_incomplete_download_is_not_published(tmp_path: Path, small_manifest) -> None:
    final, partial, metadata, _ = paths(tmp_path)

    def downloader(**kwargs) -> str:
        return str(kwargs["local_dir"])

    with pytest.raises(ModelInstallError, match="incomplete"):
        pull_model(tmp_path, downloader=downloader)

    assert not final.exists()
    assert partial.exists()
    assert not metadata.exists()
