from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np
import pytest

from utter.audio import prepare_output_path, validate_waveform, write_wav_atomic
from utter.errors import OutputError, OutputExistsError, SynthesisError


@pytest.mark.parametrize(
    "waveform",
    [
        np.array([], dtype=np.float32),
        np.array([np.nan], dtype=np.float32),
        np.array([np.inf], dtype=np.float32),
        np.zeros(10, dtype=np.float32),
        np.ones((2, 2), dtype=np.float32),
    ],
)
def test_invalid_waveforms_are_rejected(waveform: np.ndarray) -> None:
    with pytest.raises(SynthesisError):
        validate_waveform(waveform, 24_000)


def test_invalid_sample_rate_is_rejected() -> None:
    with pytest.raises(SynthesisError):
        validate_waveform(np.ones(10, dtype=np.float32), 0)


def test_write_wav_creates_mono_pcm16_file(tmp_path: Path) -> None:
    output = tmp_path / "speech.wav"
    waveform = np.array([-2.0, -0.5, 0.5, 2.0], dtype=np.float32)

    result = write_wav_atomic(output, waveform, 24_000, force=False)

    assert result == output
    with wave.open(str(output), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 24_000
        assert wav_file.getnframes() == 4
        pcm = np.frombuffer(wav_file.readframes(4), dtype="<i2")
    assert pcm.tolist() == [-32767, -16384, 16384, 32767]
    assert not list(tmp_path.glob(".*.tmp"))


def test_existing_output_is_protected_and_force_replaces_it(tmp_path: Path) -> None:
    output = tmp_path / "speech.wav"
    output.write_bytes(b"original")
    waveform = np.ones(10, dtype=np.float32) * 0.25

    with pytest.raises(OutputExistsError):
        write_wav_atomic(output, waveform, 24_000, force=False)
    assert output.read_bytes() == b"original"

    write_wav_atomic(output, waveform, 24_000, force=True)
    assert output.read_bytes().startswith(b"RIFF")


def test_output_path_validation(tmp_path: Path) -> None:
    with pytest.raises(OutputError, match=".wav"):
        prepare_output_path(tmp_path / "speech.mp3", force=False)
    with pytest.raises(OutputError, match="does not exist"):
        prepare_output_path(tmp_path / "missing" / "speech.wav", force=False)


def test_dangling_symlink_counts_as_existing_output(tmp_path: Path) -> None:
    output = tmp_path / "speech.wav"
    os.symlink(tmp_path / "missing-target", output)
    with pytest.raises(OutputExistsError):
        prepare_output_path(output, force=False)


def test_interrupt_during_wav_write_removes_temporary_file(
    tmp_path: Path, monkeypatch
) -> None:
    output = tmp_path / "speech.wav"
    waveform = np.ones(100, dtype=np.float32) * 0.25

    def interrupt_validation(*args, **kwargs) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("utter.audio._validate_written_wav", interrupt_validation)

    with pytest.raises(KeyboardInterrupt):
        write_wav_atomic(output, waveform, 24_000, force=False)

    assert not output.exists()
    assert not list(tmp_path.glob(".*.tmp"))
