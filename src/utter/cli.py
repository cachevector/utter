from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, TypeVar

import click

from utter import __version__
from utter.audio import prepare_output_path, write_wav_atomic
from utter.catalog import VOICES, resolve_language, validate_voice
from utter.config import DEFAULT_LANGUAGE, DEFAULT_VOICE, MODEL_ID
from utter.errors import InputError, UtterError
from utter.model_store import ModelStatus, get_model_status, pull_model
from utter.qwen_mlx import synthesize


T = TypeVar("T")


def _read_stdin_text() -> str:
    try:
        buffer = getattr(sys.stdin, "buffer", None)
        if buffer is None:
            return sys.stdin.read()
        return buffer.read().decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise InputError("stdin must be valid UTF-8") from error
    except OSError as error:
        raise InputError(f"could not read stdin: {error}") from error


def _emit_error(error: UtterError, json_output: bool) -> None:
    if json_output:
        click.echo(
            json.dumps(
                {
                    "success": False,
                    "error": {"code": error.code, "message": error.message},
                },
                ensure_ascii=False,
            )
        )
        if error.hint:
            click.echo(error.hint, err=True)
        return

    click.echo(f"Error: {error.message}.", err=True)
    if error.hint:
        click.echo(f"Hint: {error.hint}.", err=True)


def _run(operation: Callable[[], T], json_output: bool) -> T:
    try:
        return operation()
    except UtterError as error:
        _emit_error(error, json_output)
        raise click.exceptions.Exit(error.exit_code) from None
    except Exception as error:
        runtime_error = UtterError(f"unexpected runtime failure: {error}")
        _emit_error(runtime_error, json_output)
        raise click.exceptions.Exit(runtime_error.exit_code) from None


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="utter")
def cli() -> None:
    """Generate speech locally on Apple Silicon."""


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1000 or unit == "GB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1000
    return f"{value:.2f} GB"


def _emit_model_status(status: ModelStatus) -> None:
    click.echo(f"Model: {status.name}")
    click.echo(f"Repository: {status.repository}")
    click.echo(f"Revision: {status.revision}")
    click.echo(f"Quantization: {status.quantization}")
    click.echo(f"Runtime: {status.runtime}")
    click.echo(f"Location: {status.cache_location}")
    click.echo(f"Installed: {'yes' if status.installed else 'no'}")
    click.echo(f"Complete: {'yes' if status.complete else 'no'}")
    click.echo(f"Ready: {'yes' if status.ready else 'no'}")
    click.echo(f"Disk usage: {_format_bytes(status.disk_usage_bytes)}")
    click.echo(f"MLX-Audio: {status.mlx_audio_version or 'unknown'}")
    click.echo(f"MLX: {status.mlx_version or 'unknown'}")
    if status.issues:
        click.echo("Issues:")
        for issue in status.issues:
            click.echo(f"- {issue}")


@cli.group("models")
def models_group() -> None:
    """Install and inspect the pinned speech model."""


@models_group.command("status")
@click.option("json_output", "--json", is_flag=True, help="Emit stable JSON output.")
def models_status_command(json_output: bool) -> None:
    """Report whether the pinned model is ready."""
    status = _run(get_model_status, json_output)
    if json_output:
        click.echo(json.dumps({"model": status.to_dict()}, ensure_ascii=False))
    else:
        _emit_model_status(status)


@models_group.command("pull")
@click.option("json_output", "--json", is_flag=True, help="Emit stable JSON output.")
def models_pull_command(json_output: bool) -> None:
    """Download and validate the pinned model snapshot."""

    def operation() -> ModelStatus:
        click.echo("Resolving pinned model snapshot...", err=True)
        status = pull_model()
        click.echo("Model is ready.", err=True)
        return status

    status = _run(operation, json_output)
    if json_output:
        click.echo(
            json.dumps(
                {"success": True, "model": status.to_dict()}, ensure_ascii=False
            )
        )
    else:
        _emit_model_status(status)


@cli.command("voices")
@click.option("json_output", "--json", is_flag=True, help="Emit stable JSON output.")
def voices_command(json_output: bool) -> None:
    """List built-in Qwen CustomVoice speakers."""
    if json_output:
        click.echo(
            json.dumps(
                {
                    "voices": [
                        {
                            "id": voice.id,
                            "name": voice.name,
                            "language": voice.language,
                            "notes": voice.notes,
                        }
                        for voice in VOICES
                    ]
                },
                ensure_ascii=False,
            )
        )
        return

    click.echo(f"{'NAME':<12} {'LANGUAGE':<10} NOTES")
    for voice in VOICES:
        click.echo(f"{voice.id:<12} {voice.language:<10} {voice.notes}")


@cli.command("speak")
@click.argument("text", required=False)
@click.option("voice", "--voice", default=DEFAULT_VOICE, show_default=True)
@click.option("output", "--output", "-o", type=click.Path(path_type=Path), required=True)
@click.option("language", "--language", default=DEFAULT_LANGUAGE, show_default=True)
@click.option("style", "--style", help="Natural-language delivery instruction.")
@click.option("use_stdin", "--stdin", is_flag=True, help="Read UTF-8 text from stdin.")
@click.option("force", "--force", is_flag=True, help="Atomically replace the output.")
@click.option("json_output", "--json", is_flag=True, help="Emit stable JSON output.")
def speak_command(
    text: str | None,
    voice: str,
    output: Path,
    language: str,
    style: str | None,
    use_stdin: bool,
    force: bool,
    json_output: bool,
) -> None:
    """Synthesize TEXT to a WAV file using the installed local model."""

    def operation() -> dict[str, object]:
        if use_stdin and text is not None:
            raise InputError("cannot use positional text together with --stdin")
        input_text = _read_stdin_text() if use_stdin else text
        if input_text is None or not input_text.strip():
            raise InputError("text cannot be empty")
        selected_voice = validate_voice(voice)
        model_language = resolve_language(language)
        normalized_style = style.strip() if style and style.strip() else None
        destination = prepare_output_path(output, force)

        click.echo("Loading local model...", err=True)
        result = synthesize(
            text=input_text,
            voice=selected_voice.id,
            language=model_language,
            style=normalized_style,
        )
        click.echo("Writing WAV...", err=True)
        final_path = write_wav_atomic(
            destination,
            result.waveform,
            result.sample_rate,
            force,
        )
        return {
            "success": True,
            "output": str(final_path),
            "voice": selected_voice.id,
            "language": language,
            "model": MODEL_ID,
            "sample_rate": result.sample_rate,
            "duration_seconds": round(result.duration_seconds, 3),
        }

    response = _run(operation, json_output)
    if json_output:
        click.echo(json.dumps(response, ensure_ascii=False))
    else:
        click.echo(f"Output: {response['output']}")


def main() -> None:
    """Run the CLI and preserve the conventional Ctrl+C exit code."""
    try:
        exit_code = cli(standalone_mode=False)
        if isinstance(exit_code, int) and exit_code != 0:
            raise SystemExit(exit_code)
    except click.exceptions.Exit as error:
        raise SystemExit(error.exit_code) from None
    except click.ClickException as error:
        error.show()
        raise SystemExit(error.exit_code) from None
    except (click.Abort, KeyboardInterrupt):
        click.echo("Interrupted", err=True)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
