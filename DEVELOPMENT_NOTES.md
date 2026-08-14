# Development Notes

## Phase 0 Runtime Spike

Status: approved

Candidate runtime:

- Python: 3.12
- MLX-Audio: 0.4.8
- Model: `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit`
- Model revision: `41d3337e8b7f2843a75841595fc14e4b9a7a4b96`
- Model conversion runtime reported by its model card: MLX-Audio 0.3.0
- Target text: `This is a flower.`
- Target voice: `Ryan`
- Target language: `English`

The spike must confirm MLX GPU execution, produce a valid mono PCM-16 WAV, and
pass manual listening before implementation proceeds to the CLI.

Validated host:

- Architecture: Apple Silicon (`arm64`)
- Hardware identifier: `Mac16,10`
- Memory: 24 GB
- macOS: 27.0, build 26A5406e

Resolved runtime from `uv.lock`:

- Python: 3.12.13
- MLX-Audio: 0.4.8
- MLX: 0.32.0
- Hugging Face Hub: 1.27.0
- Transformers: 5.15.0
- NumPy: 2.5.2

First run measurements:

- Snapshot size: 3,080,145,143 bytes
- Snapshot download: 599.45 seconds, unauthenticated Hugging Face request
- Model load: 3.47 seconds
- Generation: 3.43 seconds
- Generated duration: 1.20 seconds
- Generation real-time factor: 2.86
- Peak MLX memory: 4.18 GB

Cached run with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`:

- Snapshot resolution: 0.01 seconds
- Model load: 1.92 seconds
- Generation: 1.43 seconds
- Generated duration: 1.60 seconds
- Generation real-time factor: 0.90
- Peak MLX memory: 4.41 GB

The output passed programmatic validation and macOS `afinfo` inspection as a
mono, 24 kHz, signed 16-bit PCM WAV. Generation used `Device(gpu, 0)` and no
PyTorch dependency or fallback was installed.

The cached run proves offline behavior at the Hugging Face and Transformers
software layers. A later acceptance test must also run with the machine's
network interface disabled.

Known runtime observation:

- Transformers prints a warning while constructing the Qwen tokenizer because
  the model type is `qwen3_tts` and no Transformers model class is selected.
  MLX-Audio then loads its own speech tokenizer successfully. This warning did
  not prevent generation, but normal CLI output will need to suppress or route
  it to stderr.

Manual listening result:

```text
afplay flower.wav
```

The generated file was approved after listening. Phase 1 CLI implementation was
allowed to proceed.

## Phase 1 CLI

Status: complete

Implemented:

- packaged `utter` console command and `python -m utter`
- `utter --help` and `utter --version`
- `utter voices` and stable JSON voice output
- exact preset voice validation
- canonical ISO language-code validation
- local-only Qwen CustomVoice synthesis
- optional style instructions
- explicit WAV destination and overwrite protection
- atomic mono PCM-16 WAV publication
- concise stable errors and exit categories
- JSON-only stdout discipline

The production CLI path generated and validated a real Ryan sample from the
installed snapshot with offline runtime flags. The automated suite contains 22
tests that do not load the real model.

## Phase 2 Model Management

Status: complete

Implemented:

- `utter models pull` with pinned repository and immutable revision
- `utter models status` with human and stable JSON output
- deterministic Utter-owned final, partial, metadata, and lock paths
- resumable Hugging Face downloads into a partial snapshot
- exact required-file size and model configuration validation
- exclusive pull locks and shared synthesis/status locks
- atomic snapshot publication and ready metadata writes
- idempotent adoption of the valid Phase 0 snapshot
- synthesis refusal unless files and matching metadata are ready
- installed, complete, ready, disk usage, runtime version, and issue reporting

The existing 3.08 GB Phase 0 snapshot was adopted without another transfer.
Before adoption, status correctly reported `complete: true`, `ready: false`, and
missing metadata. After `utter models pull`, status reported ready with no
issues. A subsequent real synthesis completed with offline runtime flags.

The automated suite now contains 32 tests, including interrupted download,
incomplete snapshot, adoption, ready-state, and model command JSON cases.

## Phase 3 Integration Input

Status: stdin complete

Implemented:

- `utter speak --stdin`
- strict UTF-8 decoding from the raw stdin stream
- rejection of positional text combined with `--stdin`
- empty and whitespace-only stdin rejection
- preservation of Unicode and internal/newline content passed to synthesis
- JSON-safe invalid UTF-8 errors

## Phase 3 Interrupt Handling

Status: complete

Implemented and verified:

- a console wrapper that maps Click aborts and `KeyboardInterrupt` to exit 130
- the same behavior through the `utter` entry point and `python -m utter`
- shared model-lock release through context-manager cleanup
- temporary WAV removal when interrupted before atomic publication
- no partial final destination after interrupted model loading or synthesis

A real subprocess received SIGINT during model loading. It exited 130, printed
`Interrupted` to stderr, emitted nothing to stdout, and left no destination or
hidden temporary WAV. The automated suite includes wrapper exit-code and
post-temporary-file cleanup regression tests.

## Phase 4 Integration Tests

Status: passed

Test gates:

- normal `uv run pytest`: fast unit, CLI, model-state, missing-model subprocess,
  and output tests; no model load or download
- `UTTER_RUN_MODEL_TESTS=1 uv run pytest -m model`: real adapter synthesis and
  full CLI synthesis with socket network calls blocked
- `UTTER_RUN_DOWNLOAD_TEST=1 uv run pytest -m download`: fresh pinned snapshot
  download into isolated Utter and Hugging Face caches

The real CLI integration test validates exit code, JSON-only stdout, output
metadata, WAV readability, mono channel count, PCM-16 width, 24 kHz sample rate,
nonzero duration, finite samples, and non-silent audio. The missing-model test
uses an isolated home, requires exit 3, and verifies that `speak` creates no
Hugging Face cache or output file.

Measured validation:

- fast suite: 40 passed, 3 explicitly gated tests skipped
- installed-model suite: 2 passed in 11.07 seconds
- fresh-download suite: 1 passed in 435.25 seconds

The installed-model subprocess started with DNS lookup and socket connection
functions blocked and still completed synthesis. The fresh-download test used
isolated home and Hugging Face directories, downloaded the immutable revision,
published a ready snapshot, left no partial directory, and confirmed ready
status from a second process.

Integration testing also exposed and fixed a console wrapper defect where Click
returned an internal nonzero exit code under `standalone_mode=False`. The
wrapper now propagates returned codes, and missing-model JSON failures exit 3 as
documented.

## Phase 4 Golden Audio Corpus

Status: approved

The committed corpus contains 13 cases:

- all ten prompts required by the specification
- Ryan, Aiden, Vivian, and Serena coverage
- identical Aiden baseline and warm/reassuring style-control prompts
- a native Japanese Ono_Anna case

The quality runner loads the model once, generates each selected case, writes
WAVs atomically, reopens and validates them, and records duration, generation
time, RTF, peak amplitude, RMS, and clipping count in a review manifest.

Measured generation on the target Mac:

- 13 of 13 cases generated successfully
- total generation time: 48.48 seconds
- sample format: mono, 24 kHz, PCM-16 for every file
- clipping-threshold samples: zero for every case
- longest case: 28.56-second Ryan robustness paragraph
- generated artifact set: approximately 3.3 MB

Generated files are under `artifacts/quality-review/` and ignored by Git. The
complete set was manually reviewed and approved on August 14, 2026 with no
reported listening issues. Per-case numeric scores were not assigned. The
worksheet remains in `QUALITY_REVIEW.md` for future regression reviews.

## Phase 4 M4 Benchmark

Status: passed

`scripts/benchmark_m4.py` was run on the target 10-core Apple M4 Mac mini with
24 GB RAM. Full results and reproduction instructions are in
`BENCHMARK_M4.md`.

Summary:

- cold local model load: 2.524 seconds
- model storage: 3,080,145,143 bytes
- all four warm generation cases had RTF below 1.0
- warm RTF range: 0.749-0.889
- highest observed MLX allocation: 7.719 GB for the long paragraph
- one-shot short CLI: 5.584 seconds total, RTF 2.053

The benchmark supports retaining the one-shot process architecture for MVP.

## Phase 5 License And Packaging Review

Status: passed for the current `uv` package distribution

Verified against the pinned model cards, upstream repositories, locked wheel
metadata, installed license files, and `uv tree`:

- Qwen base model and pinned MLX conversion: Apache-2.0 metadata
- MLX-Audio 0.4.8: MIT
- MLX, MLX-Metal 0.32.0 and MLX-LM 0.31.3: MIT
- Hugging Face Hub and Transformers: Apache-2.0
- tokenizers, safetensors, and SentencePiece: Apache-2.0
- Click: BSD-3-Clause
- miniaudio and python-sounddevice: MIT
- NumPy and SciPy: BSD-3-Clause with bundled component notices

`THIRD_PARTY_NOTICES.md` records the exact versions, artifact revision,
licenses, sources, and standalone-bundle caveat. Package metadata now declares
MIT, project URLs, and both license files. `uv build` produced a wheel and source
distribution containing `LICENSE` and `THIRD_PARTY_NOTICES.md`.

## MVP Acceptance

Status: complete

All acceptance criteria in `utter-spec.txt` are satisfied on the target M4:

- explicit pinned model pull and ready status
- stable voice listing and real Ryan synthesis
- valid, intelligible, selected-voice WAV output
- offline synthesis after installation
- clean invalid voice/language handling
- overwrite protection and atomic publication
- no partial output after failures or interruption
- stdin and stable JSON modes
- fast, integration, fresh-download, and real-model tests
- target M4 benchmark
- approved Ryan, Aiden, Vivian, Serena, style, long-text, and Japanese reviews
- no GUI, server, database, cloning, or unrelated architecture added

Post-MVP roadmap items remain intentionally unimplemented.

## CLI-First Agent Integration

Status: implemented

- publishable distribution renamed from the occupied PyPI name `utter` to
  `utter-mlx`
- `utter` executable, `utter` Python imports, JSON schemas, and cache paths are
  unchanged
- user-scoped `uv tool` installation documented for cross-project use
- portable `AGENTS.md` instructions added
- Python and Node subprocess integrations added without project-local MLX
  dependencies
- MCP documented as an optional future stdio adapter, not a second synthesis
  implementation

Validation:

- built distribution artifact: `utter_mlx-0.1.0-py3-none-any.whl`
- installed the wheel into isolated `UV_TOOL_DIR` and `UV_TOOL_BIN_DIR` paths
- installation exposed exactly one executable named `utter`
- invoked version, model status, and voice JSON commands outside the repository
- reused the existing user-level model cache
- generated and validated a real WAV under a separate consumer project path
