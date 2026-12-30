# Changelog

## `0.1.0-alpha.2`

Public demonstration release for `Qwen/Qwen3-0.6B-Base` with format-4 detachable capability modules.

- Added `--no-thinking` flag to `bnnms-ie` / `qwen3_cli` (passing `enable_thinking=False` to both `generate_chat` and `continue_chat` while preserving default behavior when omitted) and optional `enable_thinking` support in `Qwen3InferenceSession` / `qwen3_server`.
- Finalized quickstart `README.md` pinned to Hugging Face repository `https://huggingface.co/bnnms/bnnms-qwen3-0.6b-modular-demo` at immutable revision `47289d4e05366b267a2065ba69a20dee4c1e8fbe`, preserving per-artifact licensing disclosures (`assistant-composite.f4.safetensors` remains `license: other`, not unconditionally Apache-2.0).
- Documented `--components` and `--no-thinking` in `docs/unified-cli.md` and fixed the broken `--select-component` example in `docs/qwen3-inference.md`.
- Added bounded CPU real-checkpoint qualification script `scripts/qualify_release_demo.py` (9/9 structural checks passed, `max_abs_diff = 0.0` restoration, 5/5 development prompts matched verbatim with `enable_thinking=False` / `--no-thinking`).

Published artifact identities (revision `47289d4e05366b267a2065ba69a20dee4c1e8fbe`):

- Foundation `Qwen/Qwen3-0.6B-Base`: revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, portable identity `46711486d7bd36d6460726997814fc8741458b07f760ccd4131d46e0531388f4`
- `assistant-composite.f4.safetensors` (`assistant/assistant_residual`, `assistant/termination`; 3,212,289 params; license `other` pending review): `01a077c7630901e6bf3d600efc610614e3ebb744371b2560aed4438703ab8f21`
- `math-original.f4.safetensors` (`math/math_residual`; 3,211,264 params; requires `assistant/assistant_residual`): `d5453e134f6a05cdef470bf208930088bf11d2f9ff8ecc5a0b9f979e6eeb3120`

## `0.1.0-alpha.1`

Initial public alpha preparation.

- Installable `bnnms-ie` command for local Qwen3 inference and serving.
- Metadata-only local module discovery and explicit interactive or unattended selection.
- Format 1–4 module loading, dependency validation, transactional composition lifecycle, and per-session state.
- Limited OpenAI-compatible chat/completions HTTP API with streaming and module administration extensions.
- CPU and AMD ROCm qualification for selected Qwen3 foundation and format-4 interoperability cases.
- Legacy M59 and pinned BitNet research paths remain available through their existing interfaces.

This release does not include foundation models or production modules. BNNMS approved public redistribution of the sanitized format-4 normative specification and identity fixture, subject to applicable third-party rights; the public upstream URL will be added when available. Legacy M59 reference assets remain excluded. Model capability and retention are not qualified by interoperability tests.
