from __future__ import annotations

import argparse
import json
import time
import wave
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from utter.audio import write_wav_atomic
from utter.catalog import resolve_language, validate_voice
from utter.config import MODEL_ID, MODEL_REVISION
from utter.qwen_mlx import synthesize


DEFAULT_CORPUS = Path(__file__).resolve().parents[1] / "testdata" / "golden_corpus.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "quality-review"
REQUIRED_VOICES = {"Ryan", "Aiden", "Vivian", "Serena"}
REQUIRED_CATEGORIES = {
    "canonical",
    "application",
    "numbers",
    "punctuation",
    "pronunciation",
    "robustness",
    "style-baseline",
    "style-instruction",
    "non-english",
}


@dataclass(frozen=True)
class ReviewCase:
    id: str
    category: str
    text: str
    voice: str
    language: str
    style: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and structurally validate the Utter listening corpus."
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--case",
        action="append",
        dest="case_ids",
        help="generate only this case ID; repeat to select multiple cases",
    )
    parser.add_argument(
        "--force", action="store_true", help="replace existing WAVs atomically"
    )
    return parser.parse_args()


def load_corpus(path: Path) -> list[ReviewCase]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"could not read corpus {path}: {error}") from error
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported corpus schema version")

    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("corpus must contain at least one case")

    cases: list[ReviewCase] = []
    seen_ids: set[str] = set()
    for raw_case in raw_cases:
        try:
            case = ReviewCase(**raw_case)
        except TypeError as error:
            raise ValueError(f"invalid corpus case: {error}") from error
        if not case.id or case.id in seen_ids:
            raise ValueError(f"duplicate or empty case ID: {case.id}")
        if not case.text.strip():
            raise ValueError(f"case text is empty: {case.id}")
        validate_voice(case.voice)
        resolve_language(case.language)
        seen_ids.add(case.id)
        cases.append(case)

    voices = {case.voice for case in cases}
    categories = {case.category for case in cases}
    if not REQUIRED_VOICES.issubset(voices):
        missing = ", ".join(sorted(REQUIRED_VOICES - voices))
        raise ValueError(f"corpus is missing required voices: {missing}")
    if not REQUIRED_CATEGORIES.issubset(categories):
        missing = ", ".join(sorted(REQUIRED_CATEGORIES - categories))
        raise ValueError(f"corpus is missing required categories: {missing}")
    return cases


def select_cases(cases: list[ReviewCase], case_ids: list[str] | None) -> list[ReviewCase]:
    if not case_ids:
        return cases
    requested = set(case_ids)
    available = {case.id for case in cases}
    unknown = requested - available
    if unknown:
        raise ValueError("unknown case IDs: " + ", ".join(sorted(unknown)))
    return [case for case in cases if case.id in requested]


def inspect_waveform(waveform: np.ndarray, sample_rate: int) -> dict[str, Any]:
    audio = np.asarray(waveform, dtype=np.float32)
    absolute = np.abs(audio)
    return {
        "sample_rate": sample_rate,
        "samples": int(audio.size),
        "duration_seconds": round(audio.size / sample_rate, 3),
        "peak_absolute": round(float(absolute.max()), 6),
        "rms": round(float(np.sqrt(np.mean(np.square(audio)))), 6),
        "clipping_samples": int(np.count_nonzero(absolute >= 0.999)),
    }


def validate_written_wav(path: Path, expected: dict[str, Any]) -> None:
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1:
            raise ValueError(f"generated WAV is not mono: {path}")
        if wav_file.getsampwidth() != 2:
            raise ValueError(f"generated WAV is not PCM-16: {path}")
        if wav_file.getframerate() != expected["sample_rate"]:
            raise ValueError(f"generated WAV has wrong sample rate: {path}")
        if wav_file.getnframes() != expected["samples"]:
            raise ValueError(f"generated WAV has wrong frame count: {path}")


def generate_case(case: ReviewCase, output_dir: Path, force: bool) -> dict[str, Any]:
    started = time.perf_counter()
    result = synthesize(
        text=case.text,
        voice=case.voice,
        language=resolve_language(case.language),
        style=case.style,
    )
    generation_seconds = time.perf_counter() - started
    metrics = inspect_waveform(result.waveform, result.sample_rate)
    exact_duration = result.waveform.size / result.sample_rate
    output = write_wav_atomic(
        output_dir / f"{case.id}.wav",
        result.waveform,
        result.sample_rate,
        force,
    )
    validate_written_wav(output, metrics)
    return {
        **asdict(case),
        "output": str(output),
        "generation_seconds": round(generation_seconds, 3),
        "generation_rtf": round(generation_seconds / exact_duration, 3),
        **metrics,
        "review": {
            "status": "pending",
            "naturalness": None,
            "pronunciation": None,
            "voice_consistency": None,
            "style_adherence": None,
            "issues": [],
        },
    }


def main() -> int:
    args = parse_args()
    cases = select_cases(load_corpus(args.corpus), args.case_ids)
    output_dir = args.output_dir.expanduser().resolve(strict=False)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    total_started = time.perf_counter()
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case.id} ({case.voice}, {case.language})", flush=True)
        results.append(generate_case(case, output_dir, args.force))

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "corpus": str(args.corpus.resolve()),
        "total_generation_seconds": round(time.perf_counter() - total_started, 3),
        "cases": results,
    }
    manifest_path = output_dir / "review-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Review manifest: {manifest_path}")
    print(
        "Listen with: "
        f"for file in {output_dir}/*.wav; do afplay \"$file\"; done"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted")
        raise SystemExit(130) from None
