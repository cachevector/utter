from __future__ import annotations

import os
import tempfile
import wave
from pathlib import Path

import numpy as np

from utter.errors import OutputError, OutputExistsError, SynthesisError


def validate_waveform(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.ndim != 1:
        raise SynthesisError(f"expected a mono waveform, got shape {audio.shape}")
    if audio.size == 0:
        raise SynthesisError("speech synthesis returned an empty waveform")
    if sample_rate <= 0:
        raise SynthesisError(f"speech synthesis returned invalid sample rate {sample_rate}")
    if not np.isfinite(audio).all():
        raise SynthesisError("speech synthesis returned NaN or Inf samples")
    if not np.any(audio):
        raise SynthesisError("speech synthesis returned only silence")
    return audio


def prepare_output_path(path: Path, force: bool) -> Path:
    output = Path(os.path.abspath(os.path.expanduser(path)))
    if output.suffix.lower() != ".wav":
        raise OutputError(f"output must use a .wav extension: {output}")
    if not output.parent.exists():
        raise OutputError(f"output directory does not exist: {output.parent}")
    if not output.parent.is_dir():
        raise OutputError(f"output parent is not a directory: {output.parent}")

    occupied = os.path.lexists(output)
    if occupied and output.is_dir():
        raise OutputError(f"output path is a directory: {output}")
    if occupied and not force:
        raise OutputExistsError(
            f"output file already exists: {output}",
            "use --force to overwrite it",
        )
    return output


def write_wav_atomic(
    output: Path,
    waveform: np.ndarray,
    sample_rate: int,
    force: bool,
) -> Path:
    audio = validate_waveform(waveform, sample_rate)
    output = prepare_output_path(output, force)
    pcm = np.rint(np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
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

        _validate_written_wav(temporary_path, sample_rate, audio.size)
        if force:
            os.replace(temporary_path, output)
        else:
            try:
                os.link(temporary_path, output)
            except FileExistsError:
                raise OutputExistsError(
                    f"output file already exists: {output}",
                    "use --force to overwrite it",
                ) from None
            temporary_path.unlink()
        temporary_path = None
        return output
    except OutputError:
        raise
    except OSError as error:
        raise OutputError(f"could not write output file: {error}") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _validate_written_wav(path: Path, sample_rate: int, frames: int) -> None:
    try:
        with wave.open(str(path), "rb") as wav_file:
            valid = (
                wav_file.getnchannels() == 1
                and wav_file.getsampwidth() == 2
                and wav_file.getframerate() == sample_rate
                and wav_file.getnframes() == frames
            )
    except (OSError, wave.Error) as error:
        raise OutputError(f"could not validate written WAV: {error}") from error
    if not valid:
        raise OutputError("written WAV failed validation")
