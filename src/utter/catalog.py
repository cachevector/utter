from __future__ import annotations

from utter.errors import InvalidLanguageError, InvalidVoiceError
from utter.types import Voice


VOICES = (
    Voice("Vivian", "Vivian", "Chinese", "Bright young female voice"),
    Voice("Serena", "Serena", "Chinese", "Warm, gentle young female voice"),
    Voice("Uncle_Fu", "Uncle_Fu", "Chinese", "Low, mellow seasoned male voice"),
    Voice("Dylan", "Dylan", "Chinese", "Beijing dialect, youthful male voice"),
    Voice("Eric", "Eric", "Chinese", "Sichuan dialect, lively male voice"),
    Voice("Ryan", "Ryan", "English", "Dynamic male voice"),
    Voice("Aiden", "Aiden", "English", "Clear American male voice"),
    Voice("Ono_Anna", "Ono_Anna", "Japanese", "Playful female voice"),
    Voice("Sohee", "Sohee", "Korean", "Warm, expressive female voice"),
)

LANGUAGES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
}


def validate_voice(voice_id: str) -> Voice:
    for voice in VOICES:
        if voice.id == voice_id:
            return voice
    raise InvalidVoiceError(voice_id, [voice.id for voice in VOICES])


def resolve_language(language_code: str) -> str:
    try:
        return LANGUAGES[language_code]
    except KeyError:
        raise InvalidLanguageError(language_code, list(LANGUAGES)) from None
