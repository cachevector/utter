from __future__ import annotations

from pathlib import Path


MODEL_ID = "Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
MODEL_REPOSITORY = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
MODEL_REVISION = "41d3337e8b7f2843a75841595fc14e4b9a7a4b96"
MODEL_QUANTIZATION = "8-bit"
MODEL_SAMPLE_RATE = 24_000
DEFAULT_VOICE = "Ryan"
DEFAULT_LANGUAGE = "en"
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

MODEL_FILE_SIZES = {
    "config.json": 6_058,
    "generation_config.json": 245,
    "merges.txt": 1_671_839,
    "model.safetensors": 2_393_308_931,
    "model.safetensors.index.json": 71_786,
    "preprocessor_config.json": 127,
    "speech_tokenizer/config.json": 2_336,
    "speech_tokenizer/configuration.json": 76,
    "speech_tokenizer/model.safetensors": 682_293_092,
    "speech_tokenizer/preprocessor_config.json": 234,
    "tokenizer_config.json": 7_344,
    "vocab.json": 2_776_833,
}


def cache_root() -> Path:
    return Path.home() / "Library" / "Caches" / "utter"


def model_path() -> Path:
    return cache_root() / "models" / MODEL_ID / MODEL_REVISION


def model_metadata_path() -> Path:
    return cache_root() / "metadata" / f"{MODEL_ID}.json"


def model_lock_path() -> Path:
    return cache_root() / "locks" / f"{MODEL_ID}.lock"
