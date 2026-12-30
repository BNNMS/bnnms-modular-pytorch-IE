# Modular Qwen3 inference

## Model-directory module discovery (MOD-008A)

The interactive CLI can discover metadata-validated modules in the foundation
directory and its immediate `modules/` child. It reads Safetensors metadata and
tensor headers without loading unselected tensor payloads. Foundation weights
are excluded by their validated checkpoint structure. Discovery supports
portable format 3, named legacy format 2, and format 1 only when an explicit
`ID=PATH` mapping is supplied. Filenames for unmapped format-1 files are display
suggestions only.

```bash
# Discover and interactively select zero or more modules. Blank selection is base-only.
.venv/bin/python scripts/run_qwen3.py --model /path/to/Qwen3-0.6B --module-ask

# Discover noninteractively; parent modules must be named explicitly.
.venv/bin/python scripts/run_qwen3.py --model /path/to/Qwen3-0.6B \\
  --discover-modules --select-module assistant --select-module math

# Give an otherwise unidentified format-1 checkpoint a trusted runtime ID.
.venv/bin/python scripts/run_qwen3.py --model /path/to/Qwen3-0.6B \\
  --discover-modules --legacy-module-id assistant=modules/legacy.safetensors \\
  --select-module assistant

# Resolve an ID collision by selecting the exact candidate path.
.venv/bin/python scripts/run_qwen3.py --model /path/to/Qwen3-0.6B \\
  --discover-modules --resolve-module assistant=modules/assistant-v3.safetensors \\
  --select-module assistant
```

`--select-module` requires `--discover-modules`. `--module-ask` and
`--discover-modules` are mutually exclusive. Discovery cannot be combined with
the existing explicit `--module ID=PATH`/`--activate ID` startup mode; those
arguments retain their previous behavior. Interactive selection requires TTY
stdin and stdout, offers correction after invalid dependency selections, and
can be cancelled. The loader then reads only selected payloads, verifies their
fingerprints and exact dependency closure, and activates the complete set.
Missing parents are rejected rather than inserted. Duplicate IDs remain
unselectable until resolved with `--resolve-module ID=PATH`.

Discovery status is preliminary: header and metadata compatibility is not a
loaded module verification. Full tensor contents and fingerprints are checked
when a selected candidate is loaded. Malformed, unsupported, incompatible,
duplicate, and dependency-invalid candidates are reported and excluded.
Scans are nonrecursive and deterministic; unrelated files do not become
modules merely because their names end in `.safetensors`.

When no module is selected, inference uses the foundation alone. Discovery does
not alter the foundation identity or compatibility rules: formats 1 and 2
remain path-sensitive, while format 3 uses the portable content identity.
Discovery is supported only for the format-3 single-file foundation bundle
layout described above.

Same-composition equal-length batch execution is documented in
[`qwen3-batching.md`](qwen3-batching.md). It is opt-in through the serving
`max_batch_size` setting; the default remains one. Cached batched execution
uses independent per-session DynamicCache objects and remains subject to the
documented experimental cache-mode numerical limits.

MOD-003 adds an interactive CLI to the separate Transformers-backed runtime for local Qwen3-0.6B Base. It does not reuse or alter the M59 `Foundation` or BitNet implementations.

## Runtime requirements

Install the optional dependency in an environment that already has the project and its ROCm-capable PyTorch:

```bash
pip install -e '.[qwen]'
```

The supported foundation is a user-provided local Qwen3 model directory. Loading is local only, disables remote code, preserves BF16 weights, freezes parameters, and computes a sorted dense tensor fingerprint. The legacy identity also records four file hashes and its resolved path; formats 1 and 2 remain path-sensitive. Format 3 uses a separate path-independent identity described below.

The `qwen` extra is separate from the pinned BitNet Transformers fork. The MOD-012R qualification environment used PyTorch 2.14.1, Transformers 5.25.0.dev0, Safetensors 0.8.0, and Tokenizers 0.23.3. Other versions allowed by the package ranges are not all qualified; the implementation accommodates the legacy `past_key_values` and current `cache` APIs.

## Module formats and sites

The loader supports training format 1 `residual-swiglu`, format 2 `residual-swiglu-named`, and format 3 `residual-swiglu-named`. Format 1 requires an explicit runtime ID. Formats 2 and 3 use their embedded module ID and exact parent ID/fingerprint records. All formats validate the dense fingerprint, tensor names, shapes, layouts, dtypes, and declared site configuration. Formats 1 and 2 also require the exact legacy path-sensitive foundation identity. Format 3 requires the exact portable identity and its fingerprint. Unsupported kinds, including LoRA, are rejected.

Format 3 supports the current single-file local foundation bundle: `config.json`,
`model.safetensors`, required `tokenizer.json` and `tokenizer_config.json`, and
the recognized optional tokenizer assets. Its identity hashes the complete
parsed config, raw model weight bytes, raw supported tokenizer asset bytes, and
the dense tensor fingerprint. It contains no absolute paths. The canonical
identity JSON uses UTF-8, recursively sorted keys, compact `,`/`:` separators,
`ensure_ascii=False`, and `allow_nan=False`. Unrelated files, including
colocated module checkpoints, do not enter the identity. Sharded foundation
weights and other bundle layouts are not supported by this identity version.

The IE loads format 3 directly; it does not convert legacy modules. Migrating a
legacy module requires the training converter and the original foundation
identity that validates the source. Converted checkpoints must be written to
new paths. Legacy modules remain path-bound and are not reinterpreted as
portable. The full portable module schema and format-4 normative specification
are maintained by the training project; the approved specification must be
included or publicly linked before publishing third-party interoperability
claims. This IE repository does not currently contain that standalone normative
specification.

Only `model.layers.{index}.mlp.down_proj` sites within the actual configured layer range are supported. The loader derives dimensions from each real linear layer; it does not restrict modules to the current seven selected layers. Branch parameters retain their checkpoint dtype (the current assistant module is FP32) when placed on the model device.

For each site, the dense projection runs first. Every active branch receives the same original projection input cast to its own parameter dtype and computes:

```text
D(silu(U(x)) * V(x))
```

The residual is cast to dense-output dtype, then accumulated sequentially in sorted module-ID order. Addition therefore rounds after each branch. The runtime does not chain branches or merge weights into the foundation.

## Session lifecycle

`Qwen3ModelResidency` owns one frozen foundation, tokenizer, and loaded residual branch storage. Any number of `Qwen3InferenceSession` objects can share that residency without copying model or module weights. Each session owns its active composition, revision, conversation tokens, optional cache, generation cursor, cancellation state, and private sampling generator. Operations on one session reject overlapping calls to that same session; different sessions have independent state. Model forwards and module residency changes pass through one exclusive execution gate. `list_loaded_modules()` reports ID, format, exact fingerprint, dependencies, sites, parameter count, tensor payload bytes, dtype, device, and whether a session currently activates the module. Payload bytes measure tensor data, not allocator fragmentation or Python/module overhead.

Composition replacement validates the complete requested set before changing state. An active dependent requires its exact parent to be loaded and active. Failed changes preserve the active set, revision, conversation tokens, and KV cache. Loading or unloading inactive modules and reapplying an identical active set do not advance the revision. Unloading an active module or a parent that still has a loaded dependent is rejected; unload the dependent first.

Every effective composition change advances the revision and clears that session's KV while preserving exact token IDs. Before the next cached generation request, the session replays its saved history under the new composition. A failed replay leaves the history intact and no usable cache; a later generation can retry. Explicit `decode()` rejects stale cache state. Reset clears only that session's history and KV. Closing a child session does not unload shared branches; closing the residency after all sessions close releases them and restores the dense projections.

`generate_chat()` starts a conversation through the local tokenizer’s chat template. For later user turns, `continue_chat()` tokenizes only the new user message, adds the assistant end marker when generation stopped at a token cap, and appends IDs without decoding and retokenizing prior history. If a caller supplies a same-length or longer full prompt that diverges from saved tokens, `generate()` validates it and recomputes from that exact sequence instead of reusing an incompatible cache. A shorter full prompt is rejected until `/reset`; no committed history is silently truncated.

`generate()` defaults to uncached full-history inference. MOD-007A qualified structural cache behavior and same-mode reference parity on CPU and the RX 9070 XT under the acceptance policy, so `use_cache=True` is available as an explicit opt-in. The direct BF16 cached-versus-full comparisons still fail strict numerical equality; their discrepancies reproduce in the independent Transformers reference, and the observed greedy changes were near ties under the established policy. Keep uncached mode when matching full-sequence logits matters. Greedy generation is the default (`temperature=0`); positive temperature enables sampling, with optional nucleus `top_p`. `on_token` receives each committed token so clients can stream output. Context exhaustion stops generation without truncating prior history.

## Minimal use

```python
from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession

foundation = "./models/Qwen3-0.6B-Base"

with Qwen3InferenceSession.from_pretrained(foundation, device="cpu") as session:
    response_ids = session.generate_chat(
        [{"role": "user", "content": "What can you help me with?"}],
        max_new_tokens=64,
    )
    print(session.decode_output(response_ids))
```

For another turn, call `session.continue_chat({"role": "user", "content": "..."})`. To change modules, use `activate_module`, `deactivate_module`, or `replace_active_modules`; the next generation replays the saved history.

Start interactive chat with a local model directory:

```bash
bnnms-ie ./models/Qwen3-0.6B-Base --cpu --module-ask
```

The command asks before activating any module. Use `--gpu` for an available AMD ROCm device. The CLI defaults to uncached mode and prints generated text incrementally. `--cached` explicitly selects the experimental cache path and prints a warning.

Commands: `/help`, `/list`, `/modules`, `/load ID PATH`, `/activate ID`, `/deactivate ID`, `/unload ID`, `/composition ID1 ID2 ...`, `/module ID`, `/module off ID`, `/reset`, `/stats`, and `/exit`. Startup performs metadata-only discovery in the foundation directory and its immediate `modules/` child. `/list` shows discovered candidates, payload estimates, dependencies, and loaded/active state; `/modules` remains the loaded-only view. `/module ID` loads a compatible discovered module on demand and activates it while preserving other active modules. A required parent must already be loaded with the exact fingerprint and active; dependencies are never inserted automatically. Rejected activation leaves the current composition and conversation unchanged. `/composition` atomically replaces the whole active set. `/reset` clears conversation tokens and KV but keeps module state. Startup prints the foundation, device, active modules, and discovery counts. When no `assistant` module is active, it warns that conversational behavior is not guaranteed.

## Qualification

### MOD-003-Q production cache acceptance policy

Cache acceptance keeps three contracts separate. The policy and current
limitations are summarized in [qwen3-batching.md](qwen3-batching.md).

1. **IE versus independent reference:** under identical weights, token IDs,
   composition, dtype, device, attention implementation, positions, and masks,
   full-sequence is compared with full-sequence and cached execution with cached
   execution. Both retain `atol=1e-2, rtol=1e-3` and require exact greedy-token
   agreement. This is the existing strict parity gate; it is not widened.
2. **Structural cache correctness:** cache lengths and positions must track the
   tokens processed; masks must expose the full valid past and current sequence
   under causal attention; multi-token suffix and repeated one-token continuation
   must match the model's cache API; and history, revision invalidation, replay,
   and stale-cache rejection must satisfy the session tests. A bounded FP32
   cache/full diagnostic at `atol=rtol=1e-4` helps identify structural errors,
   but does not qualify BF16 production behavior.
3. **BF16 cached versus uncached:** these executions have different tensor shapes
   and are not assumed numerically equivalent. The earlier failed BF16
   cache/full checks remain failures against the stricter MOD-002 same-execution
   threshold. New reports must show cache/full error distributions, greedy IDs,
   top-two margins, total variation and Jensen–Shannon divergence, plus paired
   cache/full deltas for IE and reference. The IE and reference cache/full
   deltas are compared with the same strict parity threshold. A greedy change
   is classified as a near-tie only if the independent reference's full-run
   top-two margin is no greater than twice its measured cache/full maximum
   absolute logit difference; this explains sensitivity but does not erase the
   parity result or excuse a direct IE/reference mismatch.

CPU and RX 9070 XT ROCm qualification established structural cache behavior and
same-mode IE/reference parity under the unchanged thresholds. BF16 cached versus
uncached comparisons still show shape-dependent numerical differences and can
change near-tie greedy tokens. Cached execution therefore remains explicit
opt-in; uncached execution remains the CLI and runtime default. Variable-length
cached batching remains experimental and disabled by default.

Run the bounded real-checkpoint comparison from this repository:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B scripts/qualify_qwen3_inference.py --device cpu
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B scripts/qualify_qwen3_inference.py --device cuda:0 --output benchmark-results/mod-003/qualification-rocm.json
```

The qualification runner compares the same token IDs, foundation, tokenizer template, and checkpoints sequentially on each backend. Cross-engine qualification scripts require the separately available training reference and local qualification checkpoints; they are not needed to install or run the IE. The fixed comparison threshold is `atol=1e-2, rtol=1e-3`; failures are reported without widening it.

The production-selected assistant is the training project's step-800 checkpoint. The current mathematics selection record says `no_eligible_checkpoint`. The runner therefore uses saved step-750 math only for mechanical format, dependency, and composition interoperability, and labels it experimental. Its use does not qualify its learned capability or retention.

Updated MOD-012R CPU and ROCm checks compared 64 corpus cases per backend across eight prompts and eight compositions. Same-mode cross-engine logits matched exactly for those cases, and composite versus separately packaged assistant components was exact. Earlier BF16 cached-versus-full failures remain failures; later structural and same-mode reference qualification does not erase them. The experimental mathematics checkpoint remains mechanical interoperability evidence only and has no production capability or retention qualification.

Earlier ROCm qualification was resource-blocked at MOD-003-Q. Later MOD-007 and MOD-012 qualification used the RX 9070 XT; historical benchmark snapshots are development artifacts and are not included in the public source tree.

The serving runtime schedules independent request sessions over one execution worker. It does not run simultaneous forwards, heterogeneous batches, or prefix-cache integration. The server uses uncached generation and retains one foundation and one copy of each loaded module. See [qwen3-serving.md](qwen3-serving.md) for active-session limits, queue and cancellation rules, and the supported API subset.

MOD-005 adds public module and composition discovery, administrator-only module
load/unload and composition registration, and the optional exact `modules`
selection field for requests using the configured foundation model ID. See
[qwen3-serving.md](qwen3-serving.md) for schemas, separate credentials, FIFO
management ordering, dependency checks, and frontend guidance. Runtime-created
compositions are not persisted across restarts.

## Format-4 typed components (MOD-012)

The IE independently reads the approved format-4 `typed-component-container`
contract. It supports residual SwiGLU collections and EOS-logit residuals. A
package can contain several components, but startup and session activation name
each one explicitly as `LOGICAL_MODULE/COMPONENT`. Residual components execute
at their declared Qwen3 MLP down projections in the established FP32 branch
arithmetic and sorted logical-module/component order. An EOS component adds its
FP32 linear residual only to token logit 151645. Only one EOS provider may be
active; replace it explicitly rather than activating a second provider.

Format-4 modules use the portable foundation identity. Formats 1–3 retain their
existing behavior. Do not select multiple providers for the same
logical-module/component pair: original and selective variants may be present
together, but choose the intended provider by its exact discovered checkpoint
path where a duplicate selector exists. Dependencies require the exact active
component identity and are never inserted automatically. Failed activation or
replacement leaves the existing composition and cache revision intact. A
successful change advances the revision and invalidates cached state; saved
conversation token IDs are replayed before cached generation resumes.

Discover packages at startup and select an exact component:

```bash
.venv/bin/python scripts/run_qwen3.py --model /path/to/Qwen3-0.6B \
  --discover-modules \
  --select-component termination_b7_7/termination
```

For interactive use, `--module-ask` lists component types, dependencies, and
payload estimates alongside legacy modules. Enter selectors such as
`assistant/assistant_residual,termination_b7_7/termination`; when a selector is
ambiguous, append `=PATH` to choose the exact displayed checkpoint. Blank input
starts foundation-only. During chat, `/component LOGICAL/COMPONENT` activates a
discovered component and `/component off LOGICAL/COMPONENT` detaches it.
`/component replace LOGICAL/COMPONENT=PATH` explicitly resolves a provider.
`/list` displays available, active, and loaded states.

The server accepts trusted component paths in configuration using
`[[components]]` records with `id = "LOGICAL/COMPONENT"` and `path = "..."`.
Named virtual models may list exact selectors with `components = [...]`.
Format-4 components can also be registered through authenticated composition
administration. The optional request `components` array selects an exact
registered set only with the foundation model ID. Ordinary clients continue to
use standard virtual model IDs and need no modular request fields.

Format-4 serialization and mechanical interoperability do not qualify learned
capabilities. B7.7 termination and selective variants remain experimental.
