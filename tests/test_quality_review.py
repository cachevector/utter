from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from scripts.quality_review import (
    DEFAULT_CORPUS,
    REQUIRED_CATEGORIES,
    REQUIRED_VOICES,
    ReviewCase,
    generate_case,
    inspect_waveform,
    load_corpus,
    select_cases,
)
from utter.types import AudioResult


def test_golden_corpus_contains_required_cases() -> None:
    cases = load_corpus(DEFAULT_CORPUS)

    assert len(cases) == 13
    assert REQUIRED_VOICES.issubset({case.voice for case in cases})
    assert REQUIRED_CATEGORIES.issubset({case.category for case in cases})
    assert any(case.id == "long-paragraph-ryan" for case in cases)
    assert any(case.language == "ja" and case.voice == "Ono_Anna" for case in cases)


def test_style_cases_use_identical_text_and_voice() -> None:
    cases = {case.id: case for case in load_corpus(DEFAULT_CORPUS)}
    neutral = cases["style-neutral-aiden"]
    warm = cases["style-warm-aiden"]

    assert neutral.text == warm.text
    assert neutral.voice == warm.voice == "Aiden"
    assert neutral.style is None
    assert warm.style is not None


def test_select_cases_preserves_corpus_order() -> None:
    cases = load_corpus(DEFAULT_CORPUS)

    selected = select_cases(cases, ["timer-serena", "flower-ryan"])

    assert [case.id for case in selected] == ["flower-ryan", "timer-serena"]
    with pytest.raises(ValueError, match="unknown case IDs"):
        select_cases(cases, ["missing-case"])


def test_load_corpus_rejects_duplicate_ids(tmp_path: Path) -> None:
    payload = json.loads(DEFAULT_CORPUS.read_text(encoding="utf-8"))
    payload["cases"].append(payload["cases"][0])
    corpus = tmp_path / "duplicate.json"
    corpus.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate"):
        load_corpus(corpus)


def test_inspect_waveform_reports_signal_metrics() -> None:
    metrics = inspect_waveform(
        np.array([-1.0, -0.5, 0.5, 1.0], dtype=np.float32), 4
    )

    assert metrics == {
        "sample_rate": 4,
        "samples": 4,
        "duration_seconds": 1.0,
        "peak_absolute": 1.0,
        "rms": 0.790569,
        "clipping_samples": 2,
    }


def test_generate_case_writes_valid_wav_and_pending_review(
    tmp_path: Path, monkeypatch
) -> None:
    case = ReviewCase(
        id="test-case",
        category="canonical",
        text="This is a flower.",
        voice="Ryan",
        language="en",
        style=None,
    )

    monkeypatch.setattr(
        "scripts.quality_review.synthesize",
        lambda **kwargs: AudioResult(
            np.array([0.25, -0.25, 0.5, -0.5], dtype=np.float32), 24_000
        ),
    )

    result = generate_case(case, tmp_path, force=False)

    assert result["review"]["status"] == "pending"
    assert result["sample_rate"] == 24_000
    assert result["samples"] == 4
    output = Path(result["output"])
    with wave.open(str(output), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getnframes() == 4
