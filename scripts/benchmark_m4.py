from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from utter.model_store import get_model_status, model_lock, require_ready_model
from utter.qwen_mlx import _load_model, synthesize


DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1] / "artifacts" / "benchmarks" / "m4-report.json"
)


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    text: str
    voice: str
    language: str = "English"


CASES = (
    BenchmarkCase("short-aiden", "This is a flower.", "Aiden"),
    BenchmarkCase(
        "medium-vivian",
        "Tomorrow's forecast is sunny with a high of twenty-eight degrees. "
        "The afternoon will remain clear, with a light breeze from the west.",
        "Vivian",
    ),
    BenchmarkCase(
        "medium-serena",
        "Your download has completed successfully. Open the project folder, "
        "review the new files, and continue when you are ready.",
        "Serena",
    ),
    BenchmarkCase(
        "long-ryan",
        "Before leaving for the station, Maya checked the weather, charged her "
        "phone, and placed the tickets inside the front pocket of her bag. The "
        "morning streets were quiet, but the bakery on the corner was already "
        "open, filling the air with the smell of warm bread. She had enough time "
        "to buy coffee, review the day's schedule, and send a message to her "
        "brother. When the bus arrived, she found a window seat, watched the city "
        "wake up, and listened carefully for the announcement of her stop.",
        "Ryan",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Utter on the target Apple Silicon Mac."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def package_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def sysctl_value(name: str) -> str | None:
    result = subprocess.run(
        ["sysctl", "-n", name], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def hardware_profile() -> dict[str, Any]:
    result = subprocess.run(
        ["system_profiler", "SPHardwareDataType", "-json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return {}
    try:
        entries = json.loads(result.stdout).get("SPHardwareDataType", [])
    except (TypeError, ValueError):
        return {}
    if not entries:
        return {}
    entry = entries[0]
    return {
        "machine_name": entry.get("machine_name"),
        "chip": entry.get("chip_type"),
        "processor_configuration": entry.get("number_processors"),
        "physical_memory": entry.get("physical_memory"),
    }


def require_target_host() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("the M4 benchmark requires macOS on Apple Silicon")
    if mx.default_device() != mx.gpu:
        raise RuntimeError(f"MLX GPU device is not active: {mx.default_device()}")


def peak_rss_bytes() -> int:
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def audio_metrics(waveform: np.ndarray, sample_rate: int) -> dict[str, Any]:
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
        raise RuntimeError("benchmark synthesis returned invalid audio")
    duration = audio.size / sample_rate
    return {
        "sample_rate": sample_rate,
        "samples": int(audio.size),
        "audio_duration_seconds": round(duration, 3),
        "peak_absolute": round(float(np.abs(audio).max()), 6),
    }


def measure_case(case: BenchmarkCase) -> dict[str, Any]:
    mx.reset_peak_memory()
    started = time.perf_counter()
    result = synthesize(case.text, case.voice, case.language, None)
    elapsed = time.perf_counter() - started
    metrics = audio_metrics(result.waveform, result.sample_rate)
    exact_duration = result.waveform.size / result.sample_rate
    return {
        **asdict(case),
        "generation_seconds": round(elapsed, 3),
        "real_time_factor": round(elapsed / exact_duration, 3),
        "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
        "process_peak_rss_bytes": peak_rss_bytes(),
        **metrics,
    }


def measure_cli() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="utter-benchmark-") as temporary_dir:
        output = Path(temporary_dir) / "cli.wav"
        env = os.environ.copy()
        env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
            }
        )
        command = [
            sys.executable,
            "-m",
            "utter",
            "speak",
            "This is a flower.",
            "--voice",
            "Ryan",
            "-o",
            str(output),
            "--json",
        ]
        started = time.perf_counter()
        completed = subprocess.run(
            command, capture_output=True, text=True, env=env, check=False, timeout=600
        )
        elapsed = time.perf_counter() - started
        if completed.returncode != 0:
            raise RuntimeError(f"CLI benchmark failed: {completed.stderr.strip()}")
        payload = json.loads(completed.stdout)
        with wave.open(str(output), "rb") as wav_file:
            duration = wav_file.getnframes() / wav_file.getframerate()
            sample_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
        return {
            "command": "utter speak <short text> --voice Ryan -o <path> --json",
            "total_seconds": round(elapsed, 3),
            "audio_duration_seconds": round(duration, 3),
            "real_time_factor": round(elapsed / duration, 3),
            "sample_rate": sample_rate,
            "channels": channels,
            "sample_width_bytes": sample_width,
            "json_success": payload.get("success") is True,
        }


def build_report() -> dict[str, Any]:
    require_target_host()
    hardware = hardware_profile()
    status = get_model_status()
    if not status.ready:
        raise RuntimeError("model is not ready; run: utter models pull")

    mx.reset_peak_memory()
    with model_lock(exclusive=False):
        model_path = require_ready_model()
        load_started = time.perf_counter()
        _load_model(model_path)
        cold_load_seconds = time.perf_counter() - load_started
        cold_load_mlx_peak = int(mx.get_peak_memory())
        cold_load_rss = peak_rss_bytes()

    # Compile and warm the generation path without including it in measured cases.
    synthesize("Benchmark warm-up.", "Ryan", "English", None)
    measured_cases = [measure_case(case) for case in CASES]

    return {
        "schema_version": 1,
        "measured_at": datetime.now(UTC).isoformat(),
        "host": {
            "hardware_model": sysctl_value("hw.model"),
            **hardware,
            "memory_bytes": int(sysctl_value("hw.memsize") or 0),
            "architecture": platform.machine(),
            "macos_version": platform.mac_ver()[0],
        },
        "runtime": {
            "python": platform.python_version(),
            "mlx": package_version("mlx"),
            "mlx_audio": package_version("mlx-audio"),
            "numpy": package_version("numpy"),
            "mlx_device": str(mx.default_device()),
        },
        "model": {
            "id": status.id,
            "repository": status.repository,
            "revision": status.revision,
            "quantization": status.quantization,
            "disk_usage_bytes": status.disk_usage_bytes,
        },
        "cold_load": {
            "seconds": round(cold_load_seconds, 3),
            "mlx_peak_memory_bytes": cold_load_mlx_peak,
            "process_peak_rss_bytes": cold_load_rss,
        },
        "warmup_excluded": True,
        "generation_cases": measured_cases,
        "end_to_end_cli": measure_cli(),
    }


def main() -> int:
    args = parse_args()
    report = build_report()
    output = args.output.expanduser().resolve(strict=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Benchmark report: {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130) from None
