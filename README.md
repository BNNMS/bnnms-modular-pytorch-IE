# BananaMilkShakes Inference Engine (BNNMS IE)

**Detachable neural capabilities over a frozen language-model foundation.**

BNNMS IE is a PyTorch research inference engine for loading a frozen `Qwen/Qwen3-0.6B-Base` foundation once and attaching, detaching, or swapping independently trained capability modules per inference session. Foundation weights stay immutable; modules are never merged into the base checkpoint. Each session owns its active composition, conversation token history, and optional KV cache.

> **Status:** Alpha (`0.1.0a2` / `v0.1.0-alpha.2`). This repository ships inference engine source code, synthetic unit-test fixtures, and the sanitized format-4 identity specification. Foundation weights and trained module checkpoints are distributed separately under their own terms.

## Research contribution

- **Immutable frozen foundation:** dense weights are frozen and fingerprinted at load time; runtime mutations are detected and rejected.
- **Independent, detachable modules:** format 1–3 residual SwiGLU adapters and format-4 typed components (residual SwiGLU collections and EOS-logit residuals) execute in parallel off the original projection input and accumulate deterministically in sorted ID order.
- **Transactional session composition:** invalid activations, missing parents, or fingerprint mismatches fail without mutating the active composition, revision counter, or KV cache.
- **Exact restoration & replay:** detaching all modules restores exact baseline logits (`atol=0, rtol=0` in synthetic unit tests and `max_abs_diff = 0.0` in CPU real-checkpoint qualification on identical token sequences). Effective composition changes invalidate session KV cache while preserving token history for replay before cached continuation.
- **Portable content identity:** format 3 and format 4 bind modules to a path-independent foundation content identity (config, weights, tokenizer assets, and dense fingerprint).

## Minimal quickstart

Requires Python `>=3.11`, `torch>=2.6`, and `safetensors>=0.4`.

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
# For AMD ROCm, install a ROCm-enabled PyTorch wheel first using official PyTorch/AMD instructions.
.venv/bin/python -m pip install '.[qwen,serving]'
.venv/bin/bnnms-ie --version
```

Place the pinned `Qwen/Qwen3-0.6B-Base` foundation directory at `./models/Qwen3-0.6B-Base`, and place `assistant-composite.f4.safetensors` and `math-original.f4.safetensors` in `./models/Qwen3-0.6B-Base/modules/`.

Start interactive chat with metadata-only discovery and module selection:

```bash
bnnms-ie ./models/Qwen3-0.6B-Base --cpu --no-thinking --module-ask
```

Or launch directly with the published format-4 component composition:

```bash
# Foundation only
bnnms-ie ./models/Qwen3-0.6B-Base --cpu --no-thinking --modules-

# Assistant composite (residual + B7.7 termination)
bnnms-ie ./models/Qwen3-0.6B-Base --cpu --no-thinking \
  --components assistant/assistant_residual,assistant/termination

# Assistant composite + mathematics (explicitly include required parent)
bnnms-ie ./models/Qwen3-0.6B-Base --cpu --no-thinking \
  --components assistant/assistant_residual,assistant/termination,math/math_residual
```

Replace `--cpu` with `--gpu` on an AMD ROCm system with a ROCm-enabled PyTorch build. `--no-thinking` passes `enable_thinking=False` to `Qwen3-0.6B-Base`'s chat template, which is required to match the staged modules' training prompt prefix.

## Foundation and module acquisition

Public modular demo repository: https://huggingface.co/bnnms/bnnms-qwen3-0.6b-modular-demo (pinned immutable revision `47289d4e05366b267a2065ba69a20dee4c1e8fbe`).

```bash
# 1. Download pinned upstream foundation (Apache-2.0)
hf download Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --local-dir ./models/Qwen3-0.6B-Base

# 2. Download pinned BNNMS format-4 modular demonstration bundle
hf download bnnms/bnnms-qwen3-0.6b-modular-demo \
  --revision 47289d4e05366b267a2065ba69a20dee4c1e8fbe \
  --local-dir ./models/bnnms-qwen3-0.6b-modular-demo

# 3. Verify checksums and copy modules into the foundation's modules/ directory
(cd ./models/bnnms-qwen3-0.6b-modular-demo && sha256sum -c foundation-identity.json.sha256 manifest.json.sha256)
(cd ./models/bnnms-qwen3-0.6b-modular-demo/modules && sha256sum -c *.sha256)
mkdir -p ./models/Qwen3-0.6B-Base/modules
cp ./models/bnnms-qwen3-0.6b-modular-demo/modules/*.f4.safetensors ./models/Qwen3-0.6B-Base/modules/
```

| Artifact | Format & Qualification | Components | Parameter Count | Dependencies | Download URL (pinned) | License | SHA-256 / Identity |
|---|---|---|---:|---|---|---|---|
| `Qwen/Qwen3-0.6B-Base` | BF16 foundation bundle (rev `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`) | base model | ~0.6B | none | https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd | Apache-2.0 (upstream) | Identity: `46711486d7bd36d6460726997814fc8741458b07f760ccd4131d46e0531388f4` |
| `assistant-composite.f4.safetensors` | Format 4 (`experimental`) | `assistant/assistant_residual`, `assistant/termination` | 3,212,289 | `assistant/termination` requires `assistant/assistant_residual` | https://huggingface.co/bnnms/bnnms-qwen3-0.6b-modular-demo/resolve/47289d4e05366b267a2065ba69a20dee4c1e8fbe/modules/assistant-composite.f4.safetensors | `other` — pending maintainer review (`NOTICE`; CC BY-SA 3.0 share-alike review for `databricks-dolly-15k`) | `01a077c7630901e6bf3d600efc610614e3ebb744371b2560aed4438703ab8f21` |
| `math-original.f4.safetensors` | Format 4 (`experimental`) | `math/math_residual` | 3,211,264 | requires `assistant/assistant_residual` | https://huggingface.co/bnnms/bnnms-qwen3-0.6b-modular-demo/resolve/47289d4e05366b267a2065ba69a20dee4c1e8fbe/modules/math-original.f4.safetensors | Apache-2.0 (proposed; synthetic BNNMS data; see bundle `NOTICE`) | `d5453e134f6a05cdef470bf208930088bf11d2f9ff8ecc5a0b9f979e6eeb3120` |

Local directory layout expected by discovery:

```text
models/Qwen3-0.6B-Base/
├── config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── modules/
    ├── assistant-composite.f4.safetensors
    └── math-original.f4.safetensors
```

The engine does not download models automatically and disables remote model code. Format 1 legacy checkpoints require `--legacy-module-id ID=PATH`; duplicate IDs require `--resolve-module ID=PATH`.

## Interactive demonstration

During chat with `bnnms-ie --no-thinking`, activate both assistant components before dependent modules, and detach dependent components (`math/math_residual`, `assistant/termination`) **before** detaching their parent (`assistant/assistant_residual`):

```text
/list                                        # Show discovered components, deps, payload bytes, and state
/stats                                       # Check foundation-only revision & active payload bytes
/component assistant/assistant_residual      # Attach assistant residual (parent)
/component assistant/termination             # Attach B7.7 EOS termination (requires assistant_residual)
/component math/math_residual                  # Attach mathematics residual (requires assistant_residual)
/list                                        # Confirm all three components are active
/component off math/math_residual              # Detach math -> assistant-only composition
/component off assistant/termination           # Detach termination before parent
/component off assistant/assistant_residual    # Detach parent -> foundation-only composition
/stats                                       # Confirm revision incremented, active payload bytes = 0
/reset                                       # Reset conversation tokens and KV cache; keep modules
/exit                                        # Exit session
```

Uncached full-history inference is the default (`--cached` opts into experimental cached continuation).

## HTTP serving (optional)

```bash
bnnms-ie ./models/Qwen3-0.6B-Base --serve-8080 --cpu
```

Loopback OpenAI-compatible subset (`http://127.0.0.1:8080/v1`, chat completions, raw completions, SSE streaming). Pass `"chat_template_kwargs": {"enable_thinking": false}` on chat requests when running the published modules. Non-loopback binds require both `--allow-public` and `BNNMS_API_KEY`. See [docs/qwen3-serving.md](docs/qwen3-serving.md).

## Reproducibility and evaluation evidence

Run the CPU regression suite and linter from a checkout:

```bash
.venv/bin/python -m pytest -q
ruff check .
```

Default tests use deterministic synthetic fixtures (`tests/fixtures/m59_synthetic/`, seed `260501`) and the sanitized format-4 identity fixture (`tests/fixtures/qwen3-format4/reference-public.json`, SHA-256 `05ac258c521b9eaca04e4faf915b7c3a4f89251d9174316fecca6c7d9997a280`). No private training artifacts or production weights are required.

Reproduce the bounded CPU real-checkpoint qualification check (verifies hashes, dependency enforcement, parent-detach guard, exact logit restoration, cache invalidation/replay, foundation immutability, and optional development prompts):

```bash
.venv/bin/python scripts/qualify_release_demo.py \
  --foundation ./models/Qwen3-0.6B-Base \
  --assistant ./models/Qwen3-0.6B-Base/modules/assistant-composite.f4.safetensors \
  --math ./models/Qwen3-0.6B-Base/modules/math-original.f4.safetensors \
  --prompts-json ./models/bnnms-qwen3-0.6b-modular-demo/demo/prompts.json \
  --device cpu
```

Qualification evidence categories:

- **Synthetic unit tests (CPU):** foundation immutability, attachment-order independence, exact baseline logit restoration (`atol=0, rtol=0`), exact parent-fingerprint enforcement, KV-cache invalidation/replay, multi-module composition, CLI `--no-thinking`, and prompt parity pass.
- **CPU real-checkpoint qualification (`RELEASE-04-IE`, `RELEASE-05-IE`):** 9/9 structural checks passed (`max_abs_diff = 0.0` for assistant restoration, foundation restoration, and reattachment; 310/310 dense tensor SHA-256 digests unchanged; peak RSS `2,765.7 MiB`), and all 5 development prompts matched reference outputs verbatim under greedy uncached decoding with `enable_thinking=False` / `--no-thinking`.
- **MOD-012R mechanical interoperability (historical, CPU & RX 9070 XT ROCm):** 64 format-4 corpus cases per backend across 8 prompts and 8 compositions matched reference logits exactly (64/64 greedy-token agreement).
- **B9.4 sealed mathematics evaluation (historical, training repository — not re-run by this IE release):** evaluated the exact selected `assistant/assistant_residual`, B7.7 `assistant/termination`, and original `math/math_residual` module. Worked mathematics accuracy improved `15/600 → 399/600` (`2.5% → 66.5%`); strict answer-only accuracy improved `213/600 → 273/600` (`35.5% → 45.5%`). Both published module packages retain `experimental` status.

## Known limitations

- **Uncached default:** BF16 cached-versus-full comparisons exhibit shape-dependent numerical differences reproduced in the Transformers reference; keep default uncached mode for exact full-sequence parity.
- **Prompt template parity:** `--no-thinking` (or `enable_thinking=False`) is required for the published `Qwen/Qwen3-0.6B-Base` modules because the base chat template omits `<think>\n\n</think>\n\n` on generation prompts unless disabled.
- **Experimental modules:** both published packages retain `experimental` status. The B7.7 termination pilot did not pass its premature-EOS acceptance criterion (`pilot_success: false`); the math module targets narrow synthetic exact arithmetic/algebra.
- **No automatic parent insertion:** required dependencies must be selected and activated explicitly; detach dependent components before their parent.
- **Single-file foundation bundles only** for format-3/format-4 portable identity (no sharded weights).
- **Experimental / unsupported:** `max_batch_size=1` default, variable-length cached batching disabled, no heterogeneous-composition batching, no prefix-cache integration, no Flash Attention selector, no top-k sampling, no multimodal inputs, no tool calls, no CUDA claim for unified `bnnms-ie`.
- **Legacy paths:** `bnnms-decoder-v1` (M59) and pinned BitNet b1.58 remain separate research paths; `bnnms-ie` handles Qwen3 only.

## Documentation

- [Unified CLI and model-local settings](docs/unified-cli.md)
- [Qwen3 modules and runtime](docs/qwen3-inference.md)
- [OpenAI-compatible serving](docs/qwen3-serving.md)
- [Format-4 normative specification](docs/qwen3-format4-normative.md)
- [BitNet b1.58](docs/bitnet.md)
- [Windows compatibility](docs/windows.md)
- [Test fixtures and external qualification](docs/testing-fixtures.md)

## License

BNNMS-owned inference engine source code and the public format-4 normative specification are licensed under Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Separately hosted model weights, module checkpoints, and Python dependencies carry their own licenses — in particular, `assistant-composite.f4.safetensors` is **not** unconditionally Apache-2.0 (see the bundle's `NOTICE` and licensing review notes above).
