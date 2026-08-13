from __future__ import annotations

import json
import wave
from pathlib import Path

import click
import numpy as np
import pytest
from click.testing import CliRunner

from utter import __version__
from utter.cli import cli, main
from utter.errors import SynthesisError
from utter.model_store import ModelStatus
from utter.types import AudioResult


def test_help_and_version() -> None:
    runner = CliRunner()
    help_result = runner.invoke(cli, ["--help"])
    version_result = runner.invoke(cli, ["--version"])

    assert help_result.exit_code == 0
    assert "speak" in help_result.output
    assert "voices" in help_result.output
    assert "models" in help_result.output
    assert version_result.output.strip() == f"utter, version {__version__}"


def test_voices_json_is_machine_readable() -> None:
    result = CliRunner().invoke(cli, ["voices", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["voices"][5]["id"] == "Ryan"
    assert result.stderr == ""


def test_invalid_voice_returns_stable_json_error(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        ["speak", "Hello", "--voice", "ryan", "-o", str(tmp_path / "out.wav"), "--json"],
    )

    assert result.exit_code == 4
    assert json.loads(result.stdout) == {
        "success": False,
        "error": {"code": "INVALID_VOICE", "message": 'unknown voice "ryan"'},
    }
    assert "available voices" in result.stderr


def test_invalid_language_fails_before_model_load(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        ["speak", "Hello", "--language", "EN", "-o", str(tmp_path / "out.wav")],
    )

    assert result.exit_code == 4
    assert "unknown language" in result.stderr
    assert not (tmp_path / "out.wav").exists()


def test_empty_text_is_rejected(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli, ["speak", "   ", "-o", str(tmp_path / "out.wav")]
    )

    assert result.exit_code == 2
    assert "text cannot be empty" in result.stderr


def test_stdin_and_positional_text_conflict_before_reading(
    tmp_path: Path, monkeypatch
) -> None:
    read_called = False

    def fail_if_read() -> str:
        nonlocal read_called
        read_called = True
        raise AssertionError("stdin should not be read")

    monkeypatch.setattr("utter.cli._read_stdin_text", fail_if_read)
    result = CliRunner().invoke(
        cli,
        ["speak", "Hello", "--stdin", "-o", str(tmp_path / "out.wav")],
    )

    assert result.exit_code == 2
    assert "cannot use positional text together with --stdin" in result.stderr
    assert read_called is False


def test_empty_stdin_is_rejected(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        ["speak", "--stdin", "-o", str(tmp_path / "out.wav")],
        input=" \n\t",
    )

    assert result.exit_code == 2
    assert "text cannot be empty" in result.stderr


def test_invalid_utf8_stdin_is_rejected(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        ["speak", "--stdin", "-o", str(tmp_path / "out.wav"), "--json"],
        input=b"\xff\xfe",
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout)["error"] == {
        "code": "INVALID_INPUT",
        "message": "stdin must be valid UTF-8",
    }
    assert not (tmp_path / "out.wav").exists()


def test_stdin_preserves_unicode_and_newlines(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / "out.wav"
    input_text = "こんにちは。\nThis is a flower.\n"
    received: dict[str, object] = {}

    def fake_synthesize(text: str, voice: str, language: str, style: str | None):
        received["text"] = text
        return AudioResult(np.array([0.1, -0.1], dtype=np.float32), 24_000)

    monkeypatch.setattr("utter.cli.synthesize", fake_synthesize)
    result = CliRunner().invoke(
        cli,
        ["speak", "--stdin", "--language", "ja", "-o", str(output)],
        input=input_text,
    )

    assert result.exit_code == 0
    assert received["text"] == input_text
    assert output.is_file()


def test_existing_output_fails_before_model_load(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / "out.wav"
    output.write_bytes(b"keep")
    called = False

    def fake_synthesize(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr("utter.cli.synthesize", fake_synthesize)
    result = CliRunner().invoke(cli, ["speak", "Hello", "-o", str(output)])

    assert result.exit_code == 6
    assert not called
    assert output.read_bytes() == b"keep"


def test_speak_writes_wav_and_json_only_to_stdout(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / "out.wav"
    received: dict[str, object] = {}

    def fake_synthesize(text: str, voice: str, language: str, style: str | None):
        received.update(text=text, voice=voice, language=language, style=style)
        return AudioResult(np.array([0.1, -0.1], dtype=np.float32), 24_000)

    monkeypatch.setattr("utter.cli.synthesize", fake_synthesize)
    result = CliRunner().invoke(
        cli,
        [
            "speak",
            "Hello",
            "--voice",
            "Aiden",
            "--language",
            "en",
            "--style",
            "  Speak warmly.  ",
            "-o",
            str(output),
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["success"] is True
    assert payload["output"] == str(output)
    assert payload["sample_rate"] == 24_000
    assert received == {
        "text": "Hello",
        "voice": "Aiden",
        "language": "English",
        "style": "Speak warmly.",
    }
    assert "Loading local model" in result.stderr
    with wave.open(str(output), "rb") as wav_file:
        assert wav_file.getnframes() == 2


def test_synthesis_error_does_not_leave_output(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / "out.wav"

    def fake_synthesize(*args, **kwargs):
        raise SynthesisError("model exploded")

    monkeypatch.setattr("utter.cli.synthesize", fake_synthesize)
    result = CliRunner().invoke(
        cli, ["speak", "Hello", "-o", str(output), "--json"]
    )

    assert result.exit_code == 5
    assert json.loads(result.stdout)["error"]["code"] == "SYNTHESIS_FAILED"
    assert not output.exists()


def test_unexpected_error_is_concise(tmp_path: Path, monkeypatch) -> None:
    def fake_synthesize(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("utter.cli.synthesize", fake_synthesize)
    result = CliRunner().invoke(
        cli, ["speak", "Hello", "-o", str(tmp_path / "out.wav")]
    )

    assert result.exit_code == 1
    assert "unexpected runtime failure: boom" in result.stderr
    assert "Traceback" not in result.output


def model_status(*, ready: bool) -> ModelStatus:
    return ModelStatus(
        id="model",
        name="Test Model",
        repository="owner/repo",
        revision="abc123",
        quantization="8-bit",
        runtime="MLX-Audio",
        cache_location="/tmp/model",
        installed=ready,
        complete=ready,
        ready=ready,
        disk_usage_bytes=3_000_000_000 if ready else 0,
        mlx_audio_version="0.4.8",
        mlx_version="0.32.0",
        issues=() if ready else ("model directory is missing",),
    )


def test_models_status_json(monkeypatch) -> None:
    monkeypatch.setattr("utter.cli.get_model_status", lambda: model_status(ready=False))

    result = CliRunner().invoke(cli, ["models", "status", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["model"]["ready"] is False
    assert payload["model"]["issues"] == ["model directory is missing"]


def test_models_pull_json(monkeypatch) -> None:
    monkeypatch.setattr("utter.cli.pull_model", lambda: model_status(ready=True))

    result = CliRunner().invoke(cli, ["models", "pull", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["success"] is True
    assert payload["model"]["ready"] is True
    assert "Resolving pinned model" in result.stderr


def test_console_wrapper_maps_abort_to_exit_130(monkeypatch, capsys) -> None:
    def interrupted_cli(*args, **kwargs):
        raise click.Abort()

    monkeypatch.setattr("utter.cli.cli", interrupted_cli)

    with pytest.raises(SystemExit) as exit_info:
        main()

    assert exit_info.value.code == 130
    assert capsys.readouterr().err == "Interrupted\n"


def test_console_wrapper_propagates_returned_click_exit_code(monkeypatch) -> None:
    monkeypatch.setattr("utter.cli.cli", lambda *args, **kwargs: 3)

    with pytest.raises(SystemExit) as exit_info:
        main()

    assert exit_info.value.code == 3
