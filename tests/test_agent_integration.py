from __future__ import annotations

import json
from pathlib import Path

import pytest

from examples.python_subprocess import synthesize


class CompletedProcess:
    def __init__(self, returncode: int, stdout: str, stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_python_subprocess_wrapper_uses_stdin_and_absolute_output(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[dict[str, object]] = []
    expected_output = (tmp_path / "audio" / "result.wav").resolve()

    def fake_run(command, **kwargs):
        calls.append({"command": command, **kwargs})
        return CompletedProcess(
            0,
            json.dumps({"success": True, "output": str(expected_output)}),
        )

    monkeypatch.setattr("examples.python_subprocess.subprocess.run", fake_run)

    result = synthesize(
        "Hello $USER\nSecond line.",
        tmp_path / "audio" / "result.wav",
        voice="Aiden",
        style="Speak warmly.",
        utter_command="custom-utter",
    )

    assert result == expected_output
    assert expected_output.parent.is_dir()
    assert calls[0]["command"] == [
        "custom-utter",
        "speak",
        "--stdin",
        "--voice",
        "Aiden",
        "--language",
        "en",
        "--output",
        str(expected_output),
        "--json",
        "--style",
        "Speak warmly.",
    ]
    assert calls[0]["input"] == "Hello $USER\nSecond line."
    assert calls[0]["capture_output"] is True
    assert calls[0]["check"] is False


def test_python_subprocess_wrapper_reports_utter_error(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "examples.python_subprocess.subprocess.run",
        lambda *args, **kwargs: CompletedProcess(
            4,
            json.dumps(
                {
                    "success": False,
                    "error": {"code": "INVALID_VOICE", "message": "unknown voice"},
                }
            ),
            "available voices: Ryan",
        ),
    )

    with pytest.raises(RuntimeError, match="INVALID_VOICE"):
        synthesize("Hello", tmp_path / "result.wav")


def test_python_subprocess_wrapper_rejects_invalid_json(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "examples.python_subprocess.subprocess.run",
        lambda *args, **kwargs: CompletedProcess(1, "not json", "runtime failed"),
    )

    with pytest.raises(RuntimeError, match="invalid JSON"):
        synthesize("Hello", tmp_path / "result.wav")
