from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def synthesize(
    text: str,
    output: Path,
    *,
    voice: str = "Ryan",
    language: str = "en",
    style: str | None = None,
    utter_command: str = "utter",
) -> Path:
    """Generate a WAV through the globally installed Utter CLI."""
    output = output.expanduser().resolve(strict=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        utter_command,
        "speak",
        "--stdin",
        "--voice",
        voice,
        "--language",
        language,
        "--output",
        str(output),
        "--json",
    ]
    if style:
        command.extend(["--style", style])

    result = subprocess.run(
        command,
        input=text,
        text=True,
        capture_output=True,
        check=False,
    )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"Utter returned invalid JSON: {result.stdout!r}\n{result.stderr.strip()}"
        ) from error
    if result.returncode != 0:
        failure = payload.get("error", {})
        raise RuntimeError(
            f"Utter failed ({failure.get('code')}): {failure.get('message')}\n"
            f"{result.stderr.strip()}"
        )
    return Path(payload["output"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate speech through Utter.")
    parser.add_argument("text")
    parser.add_argument("output", type=Path)
    parser.add_argument("--voice", default="Ryan")
    parser.add_argument("--language", default="en")
    parser.add_argument("--style")
    args = parser.parse_args()
    output = synthesize(
        args.text,
        args.output,
        voice=args.voice,
        language=args.language,
        style=args.style,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
