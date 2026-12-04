# OpenAI-compatible modular Qwen3 server

The server provides a documented subset of the OpenAI API over one resident
Qwen3 foundation. It uses Starlette and Uvicorn; FastAPI is not required. The
separate optional dependency group is:

```bash
pip install -e '.[qwen,serving]'
```

`qwen` remains independent from the pinned BitNet Transformers fork. The server
uses the local Transformers Qwen3 implementation, the local tokenizer and chat
template, and the same residual module loader as the interactive runtime.

## Configuration and launch

The command below uses a user-provided local model and foundation-only
composition. Configured checkpoint paths remain server-owned; request bodies
cannot specify checkpoint paths. At startup, configured modules and
compositions are validated before the server starts.

Run on loopback with CPU execution and uncached generation:

```bash
bnnms-ie /path/to/local/Qwen3 --serve-8080 --cpu --no-config
```

Set `device = "cuda:0"` in the TOML to use the installed ROCm PyTorch device.
`use_cache = false` is the default. MOD-007A qualified cache structure and
same-mode IE/reference parity on CPU and ROCm under the documented acceptance
policy, so `use_cache = true` is available as an explicit serving opt-in. The
strict BF16 cached-versus-full numerical checks still fail: the same discrepancy
appears in the independent Transformers reference, and the two greedy changes
were within the policy's near-tie bound. Use uncached mode when matching full
sequence logits is required. Cache state is private to each request; no prefix
sharing is enabled. The API defaults to `127.0.0.1:8000`. Non-loopback binding requires
`api_key_env` to name an environment variable containing a nonempty bearer token,
or the explicitly unsafe `--unsafe-no-auth-remote` option. Admin operations use
a separate `admin_api_key_env` value; module changes are disabled when it is not
configured. The two credentials must differ. Secrets are never
printed or logged. `/health` is unauthenticated and reports service status and
registered model IDs. Request bodies are limited to 1 MiB by default; generation
is limited to 128 tokens in the supplied example. The queue holds four waiting
requests. `max_active_sessions` defaults to two active sessions and
`max_batch_size` defaults to one. Set `max_batch_size` above one to opt into
immediate same-composition batching. Uncached and cached rows may have unequal
logical lengths when their generation phase and composition match. Active-session capacity remains
separate from batch size. The worker does not wait to fill batches; it selects
the round-robin leader first and groups eligible peers in fairness order.
`max_batch_token_positions` defaults to 8192 padded input positions and
`max_batch_padding_fraction` defaults to 0.5, where the fraction is
`1 - real_tokens / (batch_size * longest_row)`. A group that exceeds either
limit is skipped, while the selected leader always runs alone if needed.
Mixed-composition batches are not supported. Cached decode also has separate
limits: `max_batch_cache_token_positions` defaults to 32,768 `B * P_max`
positions, `max_batch_cache_padding_fraction` defaults to 0.5 using
`1 - sum(P_i) / (B * P_max)`, and `max_batch_cache_staging_bytes` defaults to
1 GiB. The byte limit estimates temporary K/V tensors from the active cache's
actual layers, KV heads, head dimensions and dtype, including staged rows,
DynamicCache copies, returned cache and compact split buffers. It estimates
tensor payload rather than allocator usage. If a candidate group exceeds a
limit, the scheduler tries a smaller group; the selected leader still runs
alone.

Variable-length cached prefill/decode remains experimental and is not selected
by ordinary cached serving. `enable_variable_length_cached_batching` defaults to
`false`; equal-length cached batching retains its existing opt-in behavior. Set
this flag to `true` only for explicit qualification runs. The general serving
default remains uncached with `max_batch_size = 1`.

For an explicitly enabled four-session batch setup, add these values under
`[server]`:

```toml
max_active_sessions = 4
max_batch_size = 4
max_batch_token_positions = 8192
max_batch_padding_fraction = 0.5
max_batch_cache_token_positions = 32768
max_batch_cache_padding_fraction = 0.5
max_batch_cache_staging_bytes = 1073741824
enable_variable_length_cached_batching = false
```
`max_aggregate_context_tokens` defaults to 8192 reserved prompt plus generation
tokens; `stream_buffer_tokens` defaults to eight queued chunks per stream; and
`stream_backpressure_timeout_seconds` defaults to 30 seconds.

## Model-directory discovery and startup composition (MOD-008A)

At startup, the server can scan the configured foundation directory and its
immediate `modules/` child. Discovery validates Safetensors metadata and tensor
headers without loading candidate tensor payloads. Only modules explicitly
selected at startup are fully loaded and registered; merely present or
unselected files never become remotely loadable. Existing `[modules]`
registrations remain trusted and retain their existing paths and behavior.

The foundation-only virtual model (`qwen3-base` by default) always remains
foundation-only. A nonempty discovered selection is exposed under a separate
startup virtual model ID (`qwen3-selected` by default). Standard clients use
that ordinary `model` field; no modular extension is needed. The selected
composition is validated before the server app is created. If validation or
loading fails, startup exits without exposing a partial server. Startup-added
models are process-local and are not written back to TOML.

For unattended services, add to the existing server TOML:

```toml
[discovery]
enabled = true
selected_modules = ["assistant", "math"]
startup_model_id = "qwen3-selected"

# Optional format-1 mapping; keys are paths relative to the foundation
# (or absolute paths), values are trusted runtime IDs.
# [discovery.legacy_module_ids]
# "modules/legacy.safetensors" = "assistant"

# Optional exact path resolution for a duplicate discovered ID.
# [discovery.resolved_modules]
# assistant = "modules/assistant-format3.safetensors"
```

Launch with the existing server command/config:

```bash
export BNNMS_ADMIN_API_KEY="$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))')"
.venv/bin/python scripts/serve_qwen3.py --config /path/to/qwen3-local.toml
```

Or request interactive startup selection from a terminal:

```bash
.venv/bin/python scripts/serve_qwen3.py --config /path/to/qwen3-local.toml --module-ask
```

The interactive option needs TTY stdin and stdout and fails clearly otherwise.
For CLI override-based noninteractive selection, use
`--discover-modules --select-module ID` (repeat the selection flag for multiple
IDs). `--select-module` requires discovery mode. Server CLI discovery overrides
the config selection for that launch; optional mappings are supplied with
`--legacy-module-id ID=PATH`, and duplicate resolutions with
`--resolve-module ID=PATH`. Explicit `[modules]` settings are still loaded as
before. Discovered selection cannot override a conflicting explicit ID.

Formats 2 and 3 supply embedded IDs; format 1 requires an explicit mapping.
Parent modules must be selected explicitly, dependency fingerprints must match
exactly, and duplicate IDs require path resolution. Math remains experimental
mechanical interoperability evidence. Only explicitly configured or selected
modules enter the registered allowlist for public discovery and administrator
residency operations. Checkpoint paths remain server-owned and are never
returned by public endpoints.

The supplied virtual models are:

| Model ID | Composition | Status |
|---|---|---|
| `qwen3-base` | Foundation only | Foundation |
| `qwen3-assistant` | Assistant | Selected assistant checkpoint |
| `qwen3-assistant-math` | Assistant + math | Experimental step-750; mechanical interoperability only |

The server loads one foundation and each registered module once. At startup it
validates every configured composition through the runtime, including exact
dependency fingerprints. Requests select a snapshot of a registered model and
never share prompt history, random generator state, or KV. After a request, its
session is closed while shared weights stay resident. Runtime-created compositions live in
memory until server restart; they do not rewrite TOML configuration.

## Native module and composition API

The server keeps three distinct states:

- **Registered:** ID, trusted checkpoint path and qualification status from
  server configuration. These paths are never returned by the API.
- **Loaded:** validated weights resident in the one runtime. Metadata reports
  tensor payload bytes separately from allocator memory.
- **Active:** the exact sorted module set used by one inference session. Different
  sessions can use different compositions over the same resident weights.

Public discovery uses the inference credential when configured:

- `GET /v1/modules` returns registered IDs and metadata.
- `GET /v1/modules/{id}` returns one record or a structured 404.
- `GET /v1/compositions` lists configured and runtime-created compositions.

```bash
curl http://127.0.0.1:8000/v1/modules
 \
  -H "Authorization: Bearer $BNNMS_ADMIN_API_KEY"
 \
 \
 \
  -d '{"id":"qwen3-custom","modules":["assistant"]}'
```

Metadata includes kind, format, foundation identity digest and tensor
fingerprint, module fingerprint, exact parent IDs and fingerprints, sites,
parameter count, dtype, payload bytes, loaded/device/active status, and trusted
qualification status. It never includes a checkpoint path. The step-750 math
module remains experimental and mechanically interoperable only.

The following mutations require the separate administrator bearer credential.
They are disabled if `admin_api_key_env` is missing:

- `POST /v1/modules/{id}/load` and `/unload`; the body is not used to select a
  path. A repeated load is idempotent. Loading validates the pinned fingerprint
  and dependency metadata before committing residency.
- `POST /v1/compositions` with exactly `{"id":"qwen3-custom","modules":["assistant"]}`.
- `DELETE /v1/compositions/{id}`. Configured built-in IDs are protected.

Composition registration is in-memory and transactional. It rejects duplicate
or unknown IDs, duplicate modules, missing parents and parent fingerprint
mismatches. It never adds a missing parent automatically. A composition may
remain registered while one of its modules is unloaded; requests that need an
unloaded module receive HTTP 409. Loading parents is explicit. Unloading rejects
active or request-reserved modules and loaded parents with dependents. It reports
logical tensor payload bytes removed; allocator reservation may remain.

Requests enter a bounded FIFO waiting queue and are admitted up to
`max_active_sessions`. Each request reserves its immutable resolved composition
and declared token state until its session closes, so unload fails with 409
instead of invalidating waiting or active work. A generic
`ModelResidencyManager` lease tracks each child session over the Qwen residency.
Management operations share queue order and wait until active sessions finish;
module changes also use the residency's exclusive forward gate.

One worker performs one complete forward at a time. It runs each prompt prefill
as a non-preemptible operation, then advances active requests one generated
token at a time in round-robin order. This gives independent progress without
simultaneous forwards or batching. Forward time is not divided and fair turns do
not promise equal wall-clock latency. Cancellation is checked between forwards;
an already-running forward returns before its session lease and module
reservation are released. A full stream buffer causes that session to yield; if
it stays full through the configured timeout, the stream is cancelled. Other
active sessions continue to advance.

Chat and raw completion requests support an optional nonstandard `modules`
field. It selects the **exact** composition and is allowed only with the
foundation model ID (`qwen3-base`). An empty array selects foundation-only
execution. The list is checked against the same registry, loaded state, and
parent fingerprints as named compositions. It does not add to a named model's
modules. Combining it with a non-base model is rejected. Responses keep the
stable model ID `qwen3-base`; `modules` does not alter ordinary OpenAI client
requests that omit the extension.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{"model":"qwen3-base","modules":["assistant"],"messages":[{"role":"user","content":"Hi"}],"temperature":0,"max_tokens":32}'
```

For a frontend module picker, first display `GET /v1/modules`, filter to
`loaded: true`, show each trusted `qualification_status`, and submit the exact
selected IDs in `modules` while keeping `model` set to `qwen3-base`. The server
still checks parent dependencies and rejects unavailable selections.

## API subset

Implemented endpoints:

- `GET /health`
- `GET /v1/models`
- `GET /v1/modules`, `GET /v1/modules/{id}`
- `GET /v1/compositions`, `POST /v1/compositions`,
  `DELETE /v1/compositions/{id}` (admin required for mutations)
- `POST /v1/modules/{id}/load`, `POST /v1/modules/{id}/unload` (admin required)
- `POST /v1/chat/completions`
- `POST /v1/completions`

Chat accepts a complete array of text-only `system`, `developer`, `user`, and
`assistant` messages and applies the local Qwen chat template. Raw completion
accepts one string prompt. Supported fields are `model`, `stream`, `max_tokens`,
`temperature`, `top_p`, `stop`, `n=1`, and `stream_options.include_usage`.
Temperature zero uses greedy decoding. `stop` accepts one string or up to four
strings; output is held back across token boundaries until stop matching is
safe. Usage counts the actual prompt and generated token IDs. Finish reasons are
`stop` for EOS, end-of-turn or a matched stop string, and `length` for token or
context limits.

Tool calls, embeddings, image/audio/video input, constrained structured output,
Responses API, log probabilities, frequency/presence penalties, seed control,
multiple completions, and arbitrary OpenAI extensions are unsupported and are
rejected instead of ignored. This is a useful subset, not a claim of full OpenAI
API compatibility.

Example chat request:

```bash
 \
 \
  -d '{"model":"qwen3-assistant","messages":[{"role":"user","content":"Hi"}],"temperature":0,"max_tokens":64}'
```

Example streamed raw completion:

```bash
 \
 \
  -d '{"model":"qwen3-base","prompt":"Once upon a time","temperature":0,"max_tokens":32,"stream":true}'
```

Authenticated requests add `-H "Authorization: Bearer $BNNMS_API_KEY"`. An
OpenAI Python client can use the same endpoint:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
answer = client.chat.completions.create(
    model="qwen3-assistant",
    messages=[{"role": "user", "content": "Hi"}],
    temperature=0,
    max_tokens=64,
)
print(answer.choices[0].message.content)
```

Generic OpenAI-compatible frontends should use base URL
`http://127.0.0.1:8000/v1`, API key `local` when local auth is disabled, and one
of the listed model IDs. The installed OpenAI SDK was not present during
qualification; the HTTP contract was exercised with `httpx`.

## Queue, cancellation and ownership

Inference runs in a worker thread outside the ASGI event loop. Requests enter a
bounded FIFO queue; a full queue returns HTTP 429. Queued client disconnects mark
their jobs cancelled. Active cancellation is cooperative between generated
tokens. It cannot stop a model kernel already running. A disconnected stream
drains its bounded token buffer while cancellation completes, so worker
ownership is not released while generation is still running. Shutdown cancels
the active request, rejects queued requests, waits for the worker to stop, then
closes the session. Runtime errors clear request history and restore the
foundation-only composition before the next request.

Generation streaming sends SSE chunks and the standard `data: [DONE]` marker.
Chat streaming begins with the assistant role. Text is decoded cumulatively
from token prefixes, with trailing text buffered to preserve Unicode and stop
sequence boundaries. Optional final usage is enabled by
`"stream_options":{"include_usage":true}`.

There is one shared execution worker and concurrent independent session
lifetimes. Compatible sessions can share one batched forward when
`max_batch_size` is greater than one; model forwards still run sequentially.
Heterogeneous batching and prefix-cache integration are not supported.
MOD-007A established an explicit cache acceptance
result on CPU and the RX 9070 XT; uncached serving remains the default. Cache
mode can show different BF16 logits and near-tie greedy tokens from uncached
mode. The math model ID is experimental and does not imply learned capability
or retention qualification.

## MOD-006 qualification

Two- and three-session runs used foundation-only, assistant, and assistant plus
experimental math compositions. Each session's two generated token IDs matched
its isolated execution exactly. The trace shows round-robin advancement
(`0,1,2,0,1,2`) for three sessions. The foundation fingerprint was unchanged;
the shared loaded assistant and math payloads were each 12,845,056 bytes.
Math remains mechanical interoperability only.

Loopback HTTP checks covered model discovery, a foundation response, assistant
SSE chunks, and an assistant non-streaming response. Streaming text matched the
deterministic non-streaming assistant text. The runtime retained one root residency session
after request sessions closed. The real-weight cancellation trace in
cancellation checks cancel one session after a token while the
assistant plus experimental math session completes; unloading its required
assistant branch is rejected while that session is active. Deterministic fixtures additionally exercised
active-session limits, cancellation isolation, slow-stream backpressure, and
the exact interleaving trace.

Historical development measurements contained one short timing sample per
composition: foundation load was about
3.24 s; module loads about 13.5 ms each; activation and detachment took about
10–14 microseconds. An 8-token prompt plus two-token generation took 0.143 s
base, 0.113 s assistant, and 0.125 s assistant plus experimental math. Three
sessions generated six tokens in about 0.173 s after prefill; round-robin trace
and per-session prefill and first-token timings are recorded in the file.
Current process RSS was 2,375,320 KiB before and after unloading both inactive
modules, so no RSS reduction was observed; the module payloads total 25,690,112
bytes. The peak-RSS interfaces disagreed slightly, so no peak is claimed. These
are single-sample CPU observations, not stable performance estimates; no
competing-workload snapshot was recorded during timing, and session-local tensor
memory was not measured. They do not imply reduced model arithmetic or a
throughput guarantee.

## Format-4 component registration (MOD-012)

Format-4 providers are trusted server configuration entries, separate from
legacy modules:

```toml
[[components]]
id = "assistant/assistant_residual"
path = "/path/to/assistant-residual.f4.safetensors"

[[components]]
id = "termination_b7_7/termination"
path = "/path/to/termination-b7-7.f4.safetensors"

[[models]]
id = "qwen3-assistant-terminated"
modules = []
components = ["assistant/assistant_residual", "termination_b7_7/termination"]
```

Selectors identify a logical module and component; the server verifies the
checkpoint's portable foundation, component and tensor fingerprints, and exact
parent closure before exposing the model. The same pair cannot be registered
from multiple providers under one selector. Different providers can coexist as
distinct configuration IDs only when they have distinct component IDs; the
runtime rejects ambiguous providers and conflicting active EOS components.
The authenticated composition-registration API accepts a `components` array of
registered selectors. The request extension also accepts `components`, as an
exact set, only when `model` is the foundation-only model ID. Failed validation
leaves the prior session composition intact.

Format-4 packages do not change the standard OpenAI request shape for named
virtual models. Residual and EOS execution have mechanical interoperability
support; B7.7 termination and selective capability variants remain
experimental and are not capability-qualified.
