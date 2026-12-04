# Test fixtures and external qualification

## Public CPU fixtures

The ordinary test suite does not require the private training workspace or its
M59 reference bundle. Tests for the legacy `bnnms-decoder-v1` path use
`tests/fixtures/m59_synthetic/`, which contains a small random foundation,
tokenizer, residual and LoRA tensors, and expected logits.

`generate_fixture.py` uses seed `260501` and records the PyTorch version, source
hashes, tensor fingerprint, and every generated artifact hash in
`provenance.json`. Its independent functional oracle is
`reference_oracle.py`; it implements the forward operations directly with
PyTorch functional primitives and does not import the training repository or
copy model-derived source or weights. These fixtures verify loader contracts,
numerical execution, cache behavior, module attachment, and restoration. They
do not establish learned capability quality.

Regenerate the assets from the checkout root with:

```bash
.venv/bin/python tests/fixtures/m59_synthetic/generate_fixture.py
```

The Qwen3 format-4 identity tests use the sanitized, public-named fixture
`tests/fixtures/qwen3-format4/reference-public.json`. It preserves the identity
test vectors while replacing recorded local paths. BNNMS approved public
redistribution of the sanitized specification and fixture, subject to
applicable third-party rights. The public upstream reference URL will be added
when available.

## Optional real-checkpoint qualification

No test in the default `tests/` suite requires the old `reference/` assets.
Some historical real-checkpoint scripts remain optional qualification tools
and expect a separately supplied local fixture bundle at `reference/` with:

- `bmte_foundation/control-5901.safetensors`, `tokenizers.json`, and
  `reference_logits.safetensors`;
- `bmte_residual_v1/module-7303-descending-40.safetensors`,
  `provenance.json`, and `reference_logits.safetensors`;
- `bmte_lora_v1/module.json`, the manifest-named Safetensors file, and
  `reference_logits.safetensors`.

The corresponding optional scripts are `scripts/verify_rocm.py`,
`scripts/benchmark_engine.py`, and `scripts/benchmark_prefix_cache.py`. They
are not run by the clean-checkout regression suite. Their external assets are
model-derived and are not included in the source distribution; users must
obtain them through an authorized source and follow their separate terms.

Three historical Qwen3 cross-engine qualification scripts
(`qualify_qwen3_discovery.py`, `qualify_qwen3_portable.py`, and
`qualify_qwen3_inference.py`) also read training-side export artifacts, and the
last imports `bnnms_modular_training` directly. They are local qualification
tools only: the public source manifest and `.gitignore` exclude them. The IE
runtime and default test suite do not import the training repository.

The source distribution includes the tests, synthetic fixture generator and
outputs, sanitized identity fixture, and selected public documentation. It
excludes `reference/`, `benchmark-results/`, local models, checkpoints, and
the original path-bearing format-4 fixture. The legacy `examples/residual.module.json`
sample records an M80-derived identity and is excluded pending provenance and
redistribution review; it is not used by the public tests.
