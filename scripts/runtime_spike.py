from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
import wave
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np


MODEL_REPOSITORY = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
MODEL_REVISION = "41d3337e8b7f2843a75841595fc14e4b9a7a4b96"
MODEL_DIRECTORY_NAME = "Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
TEXT = "This is a flower."
VOICE = "Ryan"
LANGUAGE = "English"
MAX_TOKENS = 1200
REQUIRED_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "speech_tokenizer/config.json",
    "speech_tokenizer/model.safetensors",
    "tokenizer_config.json",
    "vocab.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prove the pinned Qwen CustomVoice model works through MLX."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("flower.wav"),
        help="WAV destination (default: flower.wav)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / "Library" / "Caches" / "utter",
        help="Utter cache root",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing output file",
    )
    return parser.parse_args()


def package_version(distribution: str) -> str:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "unknown"


def require_apple_silicon() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("Phase 0 requires macOS on Apple Silicon")


def download_model(cache_dir: Path) -> tuple[Path, float]:
    from huggingface_hub import snapshot_download

    model_dir = (
        cache_dir
        / "models"
        / MODEL_DIRECTORY_NAME
        / MODEL_REVISION
    )
    model_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    snapshot_path = Path(
        snapshot_download(
            repo_id=MODEL_REPOSITORY,
            revision=MODEL_REVISION,
            local_dir=model_dir,
        )
    )
    elapsed = time.perf_counter() - started

    missing = [name for name in REQUIRED_MODEL_FILES if not (snapshot_path / name).is_file()]
    if missing:
        raise RuntimeError(f"model snapshot is incomplete: {', '.join(missing)}")

    return snapshot_path, elapsed


def load_model(model_path: Path):
    # The local path plus offline flags prevent an accidental Hub request at load time.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import mlx.core as mx
    from mlx_audio.tts.utils import load_model as mlx_load_model

    if mx.default_device() != mx.gpu:
        raise RuntimeError(f"MLX GPU device is not active: {mx.default_device()}")

    reset_peak_memory = getattr(mx, "reset_peak_memory", None)
    if reset_peak_memory is not None:
        reset_peak_memory()

    started = time.perf_counter()
    model = mlx_load_model(model_path)
    elapsed = time.perf_counter() - started

    if getattr(model.config, "tts_model_type", None) != "custom_voice":
        raise RuntimeError("loaded artifact is not a Qwen CustomVoice model")
    if model.tokenizer is None or model.speech_tokenizer is None:
        raise RuntimeError("model tokenizers did not load completely")

    speakers = {speaker.lower() for speaker in model.get_supported_speakers()}
    languages = {language.lower() for language in model.get_supported_languages()}
    if VOICE.lower() not in speakers:
        raise RuntimeError(f"pinned model does not provide the {VOICE} voice")
    if LANGUAGE.lower() not in languages:
        raise RuntimeError(f"pinned model does not support {LANGUAGE}")

    return model, mx, elapsed


def synthesize(model, mx) -> tuple[np.ndarray, int, float, int, float]:
    started = time.perf_counter()
    results = list(
        model.generate_custom_voice(
            text=TEXT,
            speaker=VOICE,
            language=LANGUAGE,
            instruct=None,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
    )
    elapsed = time.perf_counter() - started

    if not results:
        raise RuntimeError("synthesis returned no audio")

    sample_rates = {result.sample_rate for result in results}
    if len(sample_rates) != 1:
        raise RuntimeError(f"synthesis returned mixed sample rates: {sample_rates}")
    if any(result.token_count >= MAX_TOKENS for result in results):
        raise RuntimeError("synthesis reached the token limit; output may be truncated")

    chunks = [np.asarray(result.audio, dtype=np.float32) for result in results]
    waveform = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    validate_waveform(waveform, sample_rates.pop())

    get_peak_memory = getattr(mx, "get_peak_memory", None)
    peak_memory_gb = (
        float(get_peak_memory()) / 1_000_000_000 if get_peak_memory else 0.0
    )
    return waveform, results[0].sample_rate, elapsed, sum(
        result.token_count for result in results
    ), peak_memory_gb


def validate_waveform(waveform: np.ndarray, sample_rate: int) -> None:
    if waveform.ndim != 1:
        raise RuntimeError(f"expected mono waveform, got shape {waveform.shape}")
    if waveform.size == 0:
        raise RuntimeError("synthesis returned an empty waveform")
    if sample_rate <= 0:
        raise RuntimeError(f"invalid sample rate: {sample_rate}")
    if not np.isfinite(waveform).all():
        raise RuntimeError("synthesis returned NaN or Inf samples")
    if not np.any(waveform):
        raise RuntimeError("synthesis returned only silence")


def write_wav_atomic(
    output: Path, waveform: np.ndarray, sample_rate: int, force: bool
) -> Path:
    output = output.expanduser().resolve(strict=False)
    if output.suffix.lower() != ".wav":
        raise RuntimeError(f"output must use a .wav extension: {output}")
    if not output.parent.is_dir():
        raise RuntimeError(f"output directory does not exist: {output.parent}")
    if output.exists() and not force:
        raise RuntimeError(f"output already exists: {output}; use --force to replace it")

    pcm = np.rint(np.clip(waveform, -1.0, 1.0) * 32767.0).astype("<i2")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix=f".{output.name}.",
            suffix=".tmp",
            dir=output.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            with wave.open(temporary, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(pcm.tobytes())
            temporary.flush()
            os.fsync(temporary.fileno())

        validate_wav(temporary_path, sample_rate, waveform.size)
        if force:
            os.replace(temporary_path, output)
        else:
            try:
                os.link(temporary_path, output)
            except FileExistsError:
                raise RuntimeError(
                    f"output already exists: {output}; use --force to replace it"
                ) from None
            temporary_path.unlink()
        temporary_path = None
        return output
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def validate_wav(path: Path, expected_rate: int, expected_frames: int) -> None:
    with wave.open(str(path), "rb") as wav_file:
        actual = {
            "channels": wav_file.getnchannels(),
            "sample_width": wav_file.getsampwidth(),
            "sample_rate": wav_file.getframerate(),
            "frames": wav_file.getnframes(),
        }
    expected = {
        "channels": 1,
        "sample_width": 2,
        "sample_rate": expected_rate,
        "frames": expected_frames,
    }
    if actual != expected:
        raise RuntimeError(f"written WAV failed validation: {actual}")


def directory_size(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def main() -> int:
    args = parse_args()
    require_apple_silicon()

    print(f"Model: {MODEL_REPOSITORY}@{MODEL_REVISION}", flush=True)
    model_path, download_seconds = download_model(args.cache_dir.expanduser())
    print(f"Model snapshot ready: {model_path}", flush=True)

    model, mx, load_seconds = load_model(model_path)
    print(f"MLX device: {mx.default_device()}", flush=True)

    waveform, sample_rate, generation_seconds, token_count, peak_memory_gb = synthesize(
        model, mx
    )
    output = write_wav_atomic(args.output, waveform, sample_rate, args.force)

    report = {
        "success": True,
        "output": str(output),
        "model_repository": MODEL_REPOSITORY,
        "model_revision": MODEL_REVISION,
        "model_path": str(model_path),
        "model_bytes": directory_size(model_path),
        "voice": VOICE,
        "language": LANGUAGE,
        "text": TEXT,
        "sample_rate": sample_rate,
        "samples": int(waveform.size),
        "duration_seconds": waveform.size / sample_rate,
        "token_count": token_count,
        "download_seconds": download_seconds,
        "load_seconds": load_seconds,
        "generation_seconds": generation_seconds,
        "generation_rtf": generation_seconds / (waveform.size / sample_rate),
        "peak_mlx_memory_gb": peak_memory_gb,
        "versions": {
            "python": platform.python_version(),
            "mlx": package_version("mlx"),
            "mlx_audio": package_version("mlx-audio"),
            "huggingface_hub": package_version("huggingface-hub"),
            "numpy": package_version("numpy"),
        },
    }
    print(json.dumps(report, indent=2), flush=True)
    print("Manual listening is still required: afplay " + str(output), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130) from None
    except Exception as error:
        print(f"Phase 0 failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None
