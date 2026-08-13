from __future__ import annotations

import contextlib
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from utter.catalog import LANGUAGES, VOICES
from utter.config import MAX_TOKENS
from utter.errors import SynthesisError
from utter.model_store import model_lock, require_ready_model
from utter.types import AudioResult


@lru_cache(maxsize=1)
def _load_model(path: Path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    try:
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model

        if mx.default_device() != mx.gpu:
            raise SynthesisError(f"MLX GPU device is not active: {mx.default_device()}")
        with contextlib.redirect_stdout(sys.stderr):
            model = load_model(path)
    except SynthesisError:
        raise
    except Exception as error:
        raise SynthesisError(f"could not load the local TTS model: {error}") from error

    if getattr(model.config, "tts_model_type", None) != "custom_voice":
        raise SynthesisError("installed model is not a Qwen CustomVoice model")
    if model.tokenizer is None or model.speech_tokenizer is None:
        raise SynthesisError("installed model did not load completely")

    model_voices = {voice.lower() for voice in model.get_supported_speakers()}
    expected_voices = {voice.id.lower() for voice in VOICES}
    model_languages = {language.lower() for language in model.get_supported_languages()}
    expected_languages = {language.lower() for language in LANGUAGES.values()}
    if not expected_voices.issubset(model_voices):
        raise SynthesisError("installed model voice catalog does not match Utter")
    if not expected_languages.issubset(model_languages):
        raise SynthesisError("installed model language catalog does not match Utter")
    return model


def synthesize(text: str, voice: str, language: str, style: str | None) -> AudioResult:
    with model_lock(exclusive=False):
        path = require_ready_model()
        model = _load_model(path)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                results = list(
                    model.generate_custom_voice(
                        text=text,
                        speaker=voice,
                        language=language,
                        instruct=style,
                        max_tokens=MAX_TOKENS,
                        stream=False,
                    )
                )
        except Exception as error:
            raise SynthesisError(f"speech synthesis failed: {error}") from error

    if not results:
        raise SynthesisError("speech synthesis returned no audio")
    if any(result.token_count >= MAX_TOKENS for result in results):
        raise SynthesisError("speech synthesis reached its token limit")

    sample_rates = {result.sample_rate for result in results}
    if len(sample_rates) != 1:
        raise SynthesisError("speech synthesis returned mixed sample rates")
    chunks = [np.asarray(result.audio, dtype=np.float32) for result in results]
    waveform = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    return AudioResult(
        waveform=waveform,
        sample_rate=sample_rates.pop(),
        metadata={"token_count": sum(result.token_count for result in results)},
    )
