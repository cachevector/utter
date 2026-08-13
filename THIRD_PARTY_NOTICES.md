# Third-Party Notices

Utter is distributed under the MIT License. It depends on third-party software
and downloads a separately distributed model. This file records the exact
artifacts pinned by `uv.lock` and `src/utter/config.py` as verified on August 14,
2026. It is informational and does not replace the license terms shipped by
each copyright holder.

## Model

### Qwen3-TTS 1.7B CustomVoice 8-bit MLX conversion

- Artifact: `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit`
- Revision: `41d3337e8b7f2843a75841595fc14e4b9a7a4b96`
- Upstream model: `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`
- License: Apache License 2.0
- Sources:
  - https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit
  - https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice

The pinned conversion's model-card metadata declares `apache-2.0`, identifies
the Qwen model above as its base model, and states that it was converted with
MLX-Audio 0.3.0. The upstream Qwen model-card metadata also declares
`apache-2.0`. The model repositories do not include a separate `LICENSE` file
in their snapshots, so distributors should retain the model cards and the
Apache License 2.0 text when redistributing model artifacts.

Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0

## Direct Runtime Dependencies

| Component | Locked version | License | Source |
|---|---:|---|---|
| Click | 8.4.2 | BSD-3-Clause | https://github.com/pallets/click |
| Hugging Face Hub | 1.27.0 | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| MLX-Audio | 0.4.8 | MIT | https://github.com/Blaizzy/mlx-audio |
| NumPy | 2.5.2 | BSD-3-Clause plus bundled component licenses | https://github.com/numpy/numpy |

## Principal Transitive Runtime Components

| Component | Locked version | License | Source |
|---|---:|---|---|
| MLX | 0.32.0 | MIT | https://github.com/ml-explore/mlx |
| MLX-Metal | 0.32.0 | MIT | https://github.com/ml-explore/mlx |
| MLX-LM | 0.31.3 | MIT | https://github.com/ml-explore/mlx-lm |
| Transformers | 5.15.0 | Apache-2.0 | https://github.com/huggingface/transformers |
| SentencePiece | 0.2.2 | Apache-2.0 | https://github.com/google/sentencepiece |
| miniaudio Python bindings | 1.71 | MIT | https://github.com/irmen/pyminiaudio |
| python-sounddevice | 0.5.5 | MIT | https://github.com/spatialaudio/python-sounddevice |
| SciPy | 1.18.0 | BSD-3-Clause plus bundled component licenses | https://github.com/scipy/scipy |
| safetensors | 0.8.0 | Apache-2.0 | https://github.com/huggingface/safetensors |
| tokenizers | 0.22.2 | Apache-2.0 | https://github.com/huggingface/tokenizers |

## Remaining Locked Runtime Components

The following runtime distributions are also resolved by `uv.lock` on the
target arm64 macOS installation. License expressions come from installed wheel
metadata and bundled license files.

| Component | Locked version | License |
|---|---:|---|
| annotated-doc | 0.0.5 | MIT |
| AnyIO | 4.14.2 | MIT |
| certifi | 2026.7.22 | MPL-2.0 |
| cffi | 2.1.1 | MIT-0 |
| filelock | 3.32.3 | MIT |
| fsspec | 2026.7.0 | BSD-3-Clause |
| h11 | 0.16.0 | MIT |
| hf-xet | 1.6.0 | Apache-2.0 |
| httpcore | 1.0.9 | BSD-3-Clause |
| HTTPX | 0.28.1 | BSD-3-Clause |
| idna | 3.18 | BSD-3-Clause |
| Jinja2 | 3.1.6 | BSD-3-Clause |
| markdown-it-py | 4.2.0 | MIT |
| MarkupSafe | 3.0.3 | BSD-3-Clause |
| mdurl | 0.1.2 | MIT |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause |
| protobuf | 7.35.1 | BSD-3-Clause |
| pycparser | 3.0 | BSD-3-Clause |
| Pygments | 2.20.0 | BSD-2-Clause |
| PyYAML | 6.0.3 | MIT |
| regex | 2026.7.19 | Apache-2.0 AND CNRI-Python |
| Rich | 15.0.0 | MIT |
| shellingham | 1.5.4 | ISC |
| tqdm | 4.70.0 | MPL-2.0 AND MIT |
| Typer | 0.27.1 | MIT |
| typing-extensions | 4.16.0 | PSF-2.0 |

The complete reproducible dependency graph is in `uv.lock`. Installed wheel
metadata and license files were checked for all versions in the tables above.
NumPy and SciPy contain additional notices for bundled numerical, compiler
runtime, and SIMD components. In particular, the inspected SciPy macOS wheel's
license metadata includes OpenBLAS, LAPACK, GCC Runtime Library Exception, and
libquadmath notices. Their complete upstream license bundles must accompany any
standalone redistribution that embeds those wheels. A normal `uv` installation
retains available license files in each distribution's `.dist-info` and package
directories.

## Common License Texts

- Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0
- BSD 3-Clause License: https://opensource.org/license/bsd-3-clause
- MIT License: https://opensource.org/license/mit
- Mozilla Public License 2.0: https://www.mozilla.org/MPL/2.0/
- Python Software Foundation License 2.0: https://docs.python.org/3/license.html

Before producing a standalone binary or application bundle, collect all license
files from the exact resolved wheels into the distribution and repeat this
review against the final bundled dependency set.
