from __future__ import annotations

import numpy as np
import pytest

from scripts.benchmark_m4 import CASES, audio_metrics, hardware_profile


def test_benchmark_covers_lengths_and_multiple_voices() -> None:
    assert [case.id for case in CASES] == [
        "short-aiden",
        "medium-vivian",
        "medium-serena",
        "long-ryan",
    ]
    assert {case.voice for case in CASES} == {"Ryan", "Aiden", "Vivian", "Serena"}
    assert len(CASES[-1].text) > len(CASES[1].text) > len(CASES[0].text)


def test_audio_metrics_uses_exact_waveform_shape() -> None:
    metrics = audio_metrics(np.array([0.25, -0.5, 0.75], dtype=np.float32), 3)

    assert metrics == {
        "sample_rate": 3,
        "samples": 3,
        "audio_duration_seconds": 1.0,
        "peak_absolute": 0.75,
    }


def test_hardware_profile_ignores_invalid_output(monkeypatch) -> None:
    class Result:
        returncode = 0
        stdout = "not json"

    monkeypatch.setattr("scripts.benchmark_m4.subprocess.run", lambda *args, **kwargs: Result())

    assert hardware_profile() == {}


@pytest.mark.parametrize(
    "waveform",
    [
        np.array([], dtype=np.float32),
        np.array([np.nan], dtype=np.float32),
        np.ones((2, 2), dtype=np.float32),
    ],
)
def test_audio_metrics_rejects_invalid_audio(waveform: np.ndarray) -> None:
    with pytest.raises(RuntimeError, match="invalid audio"):
        audio_metrics(waveform, 24_000)
