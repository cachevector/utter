import pytest

from utter.catalog import LANGUAGES, VOICES, resolve_language, validate_voice
from utter.errors import InvalidLanguageError, InvalidVoiceError


def test_catalog_matches_pinned_model() -> None:
    assert [voice.id for voice in VOICES] == [
        "Vivian",
        "Serena",
        "Uncle_Fu",
        "Dylan",
        "Eric",
        "Ryan",
        "Aiden",
        "Ono_Anna",
        "Sohee",
    ]
    assert LANGUAGES["en"] == "English"


def test_voice_ids_are_exact_and_case_sensitive() -> None:
    assert validate_voice("Ryan").id == "Ryan"
    with pytest.raises(InvalidVoiceError):
        validate_voice("ryan")


def test_language_codes_are_canonical_and_case_sensitive() -> None:
    assert resolve_language("ja") == "Japanese"
    with pytest.raises(InvalidLanguageError):
        resolve_language("EN")
