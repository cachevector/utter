from __future__ import annotations


class UtterError(Exception):
    code = "RUNTIME_ERROR"
    exit_code = 1

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class InputError(UtterError):
    code = "INVALID_INPUT"
    exit_code = 2


class ModelNotReadyError(UtterError):
    code = "MODEL_NOT_READY"
    exit_code = 3


class ModelInstallError(UtterError):
    code = "MODEL_PULL_FAILED"
    exit_code = 3


class InvalidVoiceError(UtterError):
    code = "INVALID_VOICE"
    exit_code = 4

    def __init__(self, voice: str, available: list[str]) -> None:
        super().__init__(
            f'unknown voice "{voice}"',
            "available voices: " + ", ".join(available),
        )


class InvalidLanguageError(UtterError):
    code = "INVALID_LANGUAGE"
    exit_code = 4

    def __init__(self, language: str, available: list[str]) -> None:
        super().__init__(
            f'unknown language "{language}"',
            "available languages: " + ", ".join(available),
        )


class SynthesisError(UtterError):
    code = "SYNTHESIS_FAILED"
    exit_code = 5


class OutputError(UtterError):
    code = "OUTPUT_ERROR"
    exit_code = 6


class OutputExistsError(OutputError):
    code = "OUTPUT_EXISTS"
