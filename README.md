# BananaMilkShakes Inference Engine

**BNNMS IE** is a research inference engine for frozen language-model foundations with independently stored, attachable modules. The foundation remains immutable; each inference session owns its active composition and cache. The project is in alpha and focuses on correctness and reproducible qualification.

No Qwen3 foundation or production module checkpoint is included. The public regression suite uses small deterministic synthetic M59-shaped fixtures generated independently for testing; they are not trained or copied from production assets. Real-model qualification requires user-provided local checkpoints and their applicable licenses.

## Supported paths

| Architecture | Current support | Hardware and status |
|---|---|---|
| Qwen3 Transformers (`Qwen3ForCausalLM`) | Unified `bnnms-ie` CLI, local model discovery, residual and format-4 typed components, interactive chat, and OpenAI-compatible serving | CPU and AMD ROCm tested on an RX 9070 XT. Foundation runs in BF16; residual modules retain their declared dtype. |
| BNNMS M59 (`bnnms-decoder-v1`) | Frozen reference foundation, residual adapters, and LoRA | CPU qualification and optional ROCm checks. This is a small research architecture, not a general model loader. |
| BitNet b1.58 2B-4T | One pinned Microsoft packed Safetensors checkpoint and architecture-specific runner in a source checkout | CPU reference/native paths; GPU depends on the installed PyTorch backend and BF16 support. Native C++ sources and the runner are not included in the Python wheel. See [BitNet support](docs/bitnet.md). |

The unified `bnnms-ie` command currently handles Qwen3 only. BitNet has a separate runner; M59 is maintained as a legacy and reference path. CUDA and other model architectures are not claimed as supported by the unified command.

## Install

Python 3.11 or newer is required. Install a PyTorch build suitable for your platform first when you need a specific CPU or ROCm build. Then install the Qwen3 and serving extras from a checkout:

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install '.[qwen,serving]'
.venv/bin/bnnms-ie --help
```

This installs `bnnms-ie` into that environment; it does not edit shell startup files or install packages globally. For ROCm, select the PyTorch wheel using the current official PyTorch/AMD instructions before installing the project extras. The package requires `torch>=2.6` and `safetensors>=0.4`. The `qwen` extra supplies Transformers; `serving` supplies Starlette and Uvicorn. The optional BitNet fork is isolated in the `bitnet` extra.

BNNMS-owned IE source is licensed under Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Model and module checkpoint licenses remain separate.

## Quick start

Place or obtain a compatible Qwen3 model directory locally. The directory needs its model configuration, supported Safetensors weights, and local tokenizer assets. The engine does not download models or execute remote model code.

Foundation-only interactive chat:

```bash
bnnms-ie ./models/Qwen3 --cpu --modules-
```

The CLI can discover local modules from the model directory and its immediate `modules/` child. It displays candidates and rejected files, but loads only selected modules. Dependency parents must be selected explicitly.

```bash
bnnms-ie ./models/Qwen3 --gpu --module-ask
# or select a known composition without prompting
bnnms-ie ./models/Qwen3 --cpu --modules-assistant
```

The model-local `bnnms-ie.toml` stores non-secret settings. First normal startup creates supported defaults; `--no-config` bypasses it, `--show-config` is read-only, and only `--save-config` persists command-line overrides. See the [complete CLI and configuration reference](docs/unified-cli.md).

Python example using a user-provided local model (no private BNNMS training artifacts required):

```python
from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession

with Qwen3InferenceSession.from_pretrained("./models/Qwen3", device="cpu") as session:
    token_ids = session.generate_chat(
        [{"role": "user", "content": "Give a one sentence greeting."}],
        max_new_tokens=64,
    )
    print(session.decode_output(token_ids))
```

## Modular architecture

Qwen3 uses typed format-4 components and compatible legacy residual checkpoints. The runtime validates foundation identity, component metadata, tensors, fingerprints, and exact dependencies before activation. Components are never merged into foundation weights. Same-type residuals use deterministic ordering and each active branch receives the original projection input. EOS-logit residuals have separate target-token and exclusivity rules.

Discovery, registration, residency, and session activation are distinct states. Composition changes are transactional. A rejected change preserves the current composition and conversation. Effective changes invalidate session KV and replay the exact saved token history before cached continuation. Unselected module payloads are not loaded during discovery.

Format 1 and 2 legacy modules retain path-sensitive identity. Format 3 uses portable content-based foundation identity. Format 4 adds typed components. The [approved format-4 normative specification](docs/qwen3-format4-normative.md) and sanitized identity fixture are included with their authoritative source hashes. The upstream training repository URL will be added when available. Do not author third-party format-4 packages from this summary alone. See [Qwen3 inference details](docs/qwen3-inference.md).

## HTTP serving

Start a loopback server:

```bash
bnnms-ie ./models/Qwen3 --serve-8080 --cpu
```

Standard clients use `http://127.0.0.1:8080/v1` and an ordinary model ID from `GET /v1/models`. Chat completions, raw completions, and SSE streaming are supported. The API is a documented subset, not full OpenAI API compatibility. Native module discovery and administrator composition endpoints are optional extensions; ordinary requests use the selected virtual model and do not need custom module fields. Remote binding requires explicit authorization and authentication. See [serving details and limits](docs/qwen3-serving.md).

## Defaults and limits

- Generation is uncached by default. Cached execution is opt-in and has documented BF16 cached-versus-full numerical differences.
- `max_batch_size=1` by default. Batching must be explicitly enabled and is limited to compatible compositions.
- Variable-length cached batching is experimental and disabled by default.
- Heterogeneous-composition batching, prefix-cache integration, speculative decoding, multimodal inputs, tool calls, and general model loading are not supported.
- The mathematics, selective, Python, and termination components have mechanical interoperability evidence only. They are not qualified as learned capabilities or for retention.
- Qwen3 and M59 are inference paths; this package does not provide production training or checkpoint conversion.

## Qualification snapshot

The MOD-012R CPU and RX 9070 XT ROCm requalification compared 64 format-4 corpus cases per backend across eight prompts and eight compositions. Same-mode cross-engine maximum, mean, and p99 absolute errors were all zero, with no tolerance violations and 64/64 greedy-token agreements on each backend. Targeted same-type component comparisons were also exact on both backends. These are interoperability and execution results, not evidence of model capability quality.

REL-003 reports **882 passed, 2 optional skips, 0 failures** in the working tree, clean public export, and extracted source distribution. The two skips are opt-in ROCm checks. Ruff passes; changed Python files pass formatting checks. The MOD-012R CPU and RX 9070 XT results cover format-4 mechanical interoperability, not learned capability quality. Detailed MOD-012R artifacts remain ignored and are not part of the public contents.

## Roadmap

No separately approved public roadmap was found in the repository. Legacy training-derived test assets are excluded and are not required for regression testing. Cached and variable-length cached batching remain opt-in/experimental. Broader optimization or new architecture work is not promised by this alpha.

## Release readiness and licensing

The wheel contains IE source, not its separately installed Python dependencies. The resolved validation-environment inventory and SBOM are in [dependency inventory](docs/dependency-inventory.md) and [SPDX SBOM](docs/dependency-sbom.spdx.json). PyTorch platform distributions carry their own third-party notices; use the notices supplied with the exact installed wheel.

The local development workspace may retain ignored legacy M59 reference assets and a path-bearing shared format-4 fixture. They are excluded from public exports. The test suite uses deterministic synthetic fixtures described in [test fixtures and external qualification](docs/testing-fixtures.md), plus the approved sanitized format-4 identity fixture. Historical `benchmark-results/` reports include machine-specific paths and are ignored; do not publish them wholesale. Licenses attached to downloaded model weights remain separate.

## Documentation

- [Unified CLI and model-local settings](docs/unified-cli.md)
- [Qwen3 modules and runtime](docs/qwen3-inference.md)
- [OpenAI-compatible serving](docs/qwen3-serving.md)
- [BitNet b1.58](docs/bitnet.md)
- [Windows compatibility](docs/windows.md)
- [Test fixtures and external qualification](docs/testing-fixtures.md)

## Development checks

```bash
.venv/bin/python -m pytest -q
ruff check .
```
