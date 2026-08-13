from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from utter.config import MODEL_FILE_SIZES, MODEL_ID, MODEL_REVISION


RUN_MODEL_TESTS = os.environ.get("UTTER_RUN_MODEL_TESTS") == "1"
RUN_DOWNLOAD_TEST = os.environ.get("UTTER_RUN_DOWNLOAD_TEST") == "1"
MODEL_SKIP_REASON = "set UTTER_RUN_MODEL_TESTS=1 to run real-model tests"
DOWNLOAD_SKIP_REASON = "set UTTER_RUN_DOWNLOAD_TEST=1 to run the fresh download test"


def run_utter(
    arguments: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "utter", *arguments]
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        check=False,
    )


def assert_valid_wav(path: Path) -> None:
    assert path.is_file()
    with wave.open(str(path), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 24_000
        assert wav_file.getnframes() > 0
        frames = wav_file.readframes(wav_file.getnframes())

    waveform = np.frombuffer(frames, dtype="<i2")
    assert waveform.size > 0
    assert np.isfinite(waveform).all()
    assert np.any(waveform)


@pytest.mark.integration
def test_missing_model_fails_without_downloading(tmp_path: Path) -> None:
    isolated_home = tmp_path / "home"
    isolated_home.mkdir()
    output = tmp_path / "missing-model.wav"
    env = os.environ.copy()
    env.update(
        {
            "HOME": str(isolated_home),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )

    result = run_utter(
        ["speak", "This is a flower.", "-o", str(output), "--json"], env=env
    )

    assert result.returncode == 3
    payload = json.loads(result.stdout)
    assert payload["error"]["code"] == "MODEL_NOT_READY"
    assert "utter models pull" in result.stderr
    assert not output.exists()
    assert not (isolated_home / ".cache" / "huggingface").exists()


@pytest.mark.integration
@pytest.mark.model
@pytest.mark.skipif(not RUN_MODEL_TESTS, reason=MODEL_SKIP_REASON)
def test_real_engine_synthesizes_finite_audio() -> None:
    from utter.qwen_mlx import synthesize

    result = synthesize(
        text="This is a flower.",
        voice="Ryan",
        language="English",
        style=None,
    )

    assert result.sample_rate == 24_000
    assert result.waveform.ndim == 1
    assert result.waveform.size > 0
    assert np.isfinite(result.waveform).all()
    assert np.any(result.waveform)
    assert result.duration_seconds > 0


@pytest.mark.integration
@pytest.mark.model
@pytest.mark.skipif(not RUN_MODEL_TESTS, reason=MODEL_SKIP_REASON)
def test_real_cli_synthesizes_with_network_calls_blocked(
    tmp_path: Path,
) -> None:
    output = tmp_path / "offline-flower.wav"
    sitecustomize_dir = tmp_path / "network-block"
    sitecustomize_dir.mkdir()
    sitecustomize_dir.joinpath("sitecustomize.py").write_text(
        """
import socket

def blocked(*args, **kwargs):
    raise RuntimeError("network access blocked by Utter integration test")

class BlockedSocket(socket.socket):
    def connect(self, *args, **kwargs):
        return blocked(*args, **kwargs)

    def connect_ex(self, *args, **kwargs):
        return blocked(*args, **kwargs)

socket.socket = BlockedSocket
socket.create_connection = blocked
socket.getaddrinfo = blocked
""".lstrip(),
        encoding="utf-8",
    )
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(sitecustomize_dir), existing_pythonpath) if part
    )
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )

    result = run_utter(
        [
            "speak",
            "This is a flower.",
            "--voice",
            "Ryan",
            "--language",
            "en",
            "-o",
            str(output),
            "--json",
        ],
        env=env,
        timeout=600,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["success"] is True
    assert payload["output"] == str(output)
    assert payload["voice"] == "Ryan"
    assert payload["sample_rate"] == 24_000
    assert payload["duration_seconds"] > 0
    assert_valid_wav(output)


@pytest.mark.integration
@pytest.mark.download
@pytest.mark.skipif(not RUN_DOWNLOAD_TEST, reason=DOWNLOAD_SKIP_REASON)
def test_fresh_model_pull_into_isolated_cache(tmp_path: Path) -> None:
    isolated_home = tmp_path / "home"
    hf_home = tmp_path / "huggingface"
    isolated_home.mkdir()
    hf_home.mkdir()
    env = os.environ.copy()
    env.update({"HOME": str(isolated_home), "HF_HOME": str(hf_home)})

    pull = run_utter(["models", "pull", "--json"], env=env, timeout=3_600)

    assert pull.returncode == 0, pull.stderr
    payload = json.loads(pull.stdout)
    assert payload["success"] is True
    assert payload["model"]["ready"] is True
    expected_size = sum(MODEL_FILE_SIZES.values())
    assert payload["model"]["disk_usage_bytes"] >= expected_size

    model_path = (
        isolated_home
        / "Library"
        / "Caches"
        / "utter"
        / "models"
        / MODEL_ID
        / MODEL_REVISION
    )
    assert model_path.is_dir()
    assert not model_path.with_name(f"{MODEL_REVISION}.partial").exists()

    status = run_utter(["models", "status", "--json"], env=env)
    assert status.returncode == 0
    assert json.loads(status.stdout)["model"]["ready"] is True
