# Unified `bnnms-ie` command

Install into the active virtual environment from the repository root:

```bash
python -m pip install -e '.[qwen,serving]'
bnnms-ie --help
bnnms-ie --version
```

This adds a console command to that environment's `bin/` directory; it does not
edit shell startup files or install packages globally. The `qwen` extra remains
separate from the pinned BitNet Transformers fork. The unified front end
currently supports Qwen3 directories. BitNet is identified from `config.json`
and receives an actionable message pointing to its architecture-specific
`scripts/run_bitnet.py` entry point.

For an existing ROCm environment where PyTorch and the optional runtime packages
are already installed, preserve those versions and install only the project
entry point with:

```bash
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
```

## Compact and conventional options

| Compact form | Conventional form | Effect |
|---|---|---|
| `--serve-8080` | `--serve --port 8080` | Start loopback HTTP serving on port 8080 |
| `--no-serve` | `--no-serve` | Override configured serving and start interactive chat |
| `--gpu` | `--device rocm` | Select ROCm device 0; errors if unavailable |
| `--cpu` | `--device cpu` | Force CPU |
| `--temp-0.7` | `--temperature 0.7` | Set runtime sampling temperature (0 is greedy) |
| `--topp-0.95` | `--top-p 0.95` | Set nucleus sampling |
| `--ctx-32k` | `--context-size 32768` | Cap usable context at 32 × 1024 tokens |
| `--np-4` | `--slots 4` | Allow four active server sessions; does not enable batching |
| `--batch-4` | `--batch-size 4` | Set existing same-composition server batch limit; requires at least four session slots |
| `--modules-assistant,math` | `--modules assistant,math` | Select this exact discovered module set |
| `--modules-` | `--modules ""` | Explicitly select foundation only |
| `--module-ask` | `--module-ask` | Discover and interactively select modules |
| — | `--components LOGICAL/COMPONENT[,...]` | Select exact discovered format-4 component selectors (cannot combine with `--module-ask` or explicit `[modules].paths`) |
| — | `--no-thinking` | Pass `enable_thinking=False` to the local chat template on initial and subsequent interactive turns (server uses `chat_template_kwargs.enable_thinking`) |
| `--verbose` | `--verbose` | Enable debug logging |
| — | `--max-new-tokens N` | Set the generation limit |
| — | `--host HOST` | Set server host; remote bind requires runtime authorization |
| — | `--no-config` | Ignore model-local configuration |
| — | `--show-config` | Print effective settings and their source, without loading weights |
| — | `--save-config` | Atomically save the effective settings to `bnnms-ie.toml` |
| — | `--allow-public` | Explicitly authorize non-loopback serving; `BNNMS_API_KEY` remains required |

`--serve-PORT`, `--np-N`, `--batch-N`, `--temp-V`, `--topp-V`, and
`--modules-ID[,ID...]` require the value in the same argument. The long forms
accept separate values. In context values, `k` means 1024. Duplicate scalar options, invalid ranges, conflicting
CPU/GPU choices, and unknown options are errors; values are never clamped.
Repeated `--legacy-module-id ID=PATH` and `--resolve-module ID=PATH` are
supported for discovery compatibility.

Flash Attention selection (`--fa`, `--no-fa`) and top-k sampling (`--topk-N`)
are rejected with an explicit unsupported-feature error. The current Qwen3
loader does not expose an attention implementation selector or top-k sampling.
Context size is a safe upper bound: values above the foundation's native limit
are rejected; no context extension is attempted. `--batch-N` only configures the
existing same-composition batching path; it does not make different module
compositions compatible. Defaults remain `max_batch_size = 1`, uncached
execution, and variable-length cached batching disabled.

## Model-local configuration

`bnnms-ie.toml` is read from the model directory. Values override built-in
defaults; explicit CLI values override only their individual settings. Relative
module paths, legacy ID mappings, and duplicate resolutions are resolved from
the model directory. Only the following settings are accepted:

```toml
[server]
enabled = true
port = 8080
host = "127.0.0.1"
max_active_sessions = 2
max_batch_size = 1
max_generation_tokens = 512

[inference]
device = "auto" # auto, cpu, rocm, or rocm:0
context_size = 32768 # positive and no greater than the model native limit

[sampling]
temperature = 0.0
top_p = 1.0

[modules]
active = ["assistant"]
model_id = "qwen3-selected"
# Checkpoint paths must remain inside this model directory; relative paths start here.
[modules.paths]
# assistant = "modules/assistant-format3.safetensors"
# Legacy format-1 mappings: path = runtime ID.
[modules.legacy_module_ids]
# "modules/legacy.safetensors" = "assistant"
# Duplicate format-2/3 ID resolution: ID = exact candidate path.
[modules.resolved_modules]
# assistant = "modules/assistant-format3.safetensors"
```

On first normal startup with a valid model directory, `bnnms-ie` writes a
`bnnms-ie.toml` containing all supported built-in defaults, with
`context_size` set to the model's native limit. The file is created atomically
and an existing file is never replaced by automatic initialization. CLI
overrides affect only that launch; use `--save-config` to persist effective
values. `--no-config` skips reading and automatic creation. `--show-config`
never creates or changes the file. If the model directory cannot be written,
the CLI prints a warning and continues with in-memory defaults. The separate
architectural `config.json` is read only.

Unknown keys, malformed TOML, invalid values, and unsupported architectures
fail before model weights are loaded. Configuration never contains credentials,
and it is not part of foundation or module identity. `--show-config` reads
`config.json` to identify Qwen3, but does not instantiate the model or read its
weights. Normal startup never writes configuration; only `--save-config` does,
using a same-directory temporary file and atomic replacement.

`modules.active` selects an exact composition. It does not insert missing
parents. IDs without configured paths are resolved through MOD-008 metadata-only
discovery in the model directory and its immediate `modules/` child. Selected
modules are then fully validated by the existing loader. `--modules` replaces
the configured active list. `--module-ask` supersedes that list and requires a
terminal. It cannot be combined with configured explicit module paths.

For a discovered startup composition, `qwen3-base` stays foundation-only and
the selected set is exposed under `modules.model_id`. Empty selection stays
foundation-only. Modules are not remotely loadable unless included in the
server's startup registry or approved by its existing administrator API.

Interactive chat performs the same header-only discovery automatically.
`/list` shows each discovered module's preliminary compatibility, dependencies,
payload estimate, and loaded/active state, along with rejected candidates and
reasons. `/module ID` loads one compatible candidate only when activated; it
does not select its parents automatically. Required parents must already be
active with matching fingerprints. Startup reports the model, device,
composition, and discovery counts, and warns when no `assistant` module is
active. A rejected activation leaves the current composition and conversation
unchanged. `/modules` remains available as the loaded-only listing.

## Examples

Interactive selection:

```bash
bnnms-ie ./Qwen3 --gpu --module-ask
```

Configured unattended interactive chat:

```toml
[inference]
device = "auto"

[sampling]
temperature = 0.0
top_p = 1.0

[modules]
active = ["assistant"]
```

Start the server with a discovered assistant composition:

```bash
bnnms-ie ./Qwen3 --serve-8080 --gpu --modules-assistant
```

Model-local server settings can be overridden one at a time:

```bash
bnnms-ie ./Qwen3 --serve-9090 --temp-0.7
```

The two overrides are applied per setting. Context overrides only lower the
usable context bound and are checked against the model configuration. Remote
binding requires both `--allow-public` and a nonempty `BNNMS_API_KEY` environment
variable. `BNNMS_ADMIN_API_KEY` is a separate optional credential for management
operations; neither secret is written to model configuration.

For the legacy entry points, `scripts/run_qwen3.py` remains a compatible wrapper
around the same package implementation, and `scripts/serve_qwen3.py` retains its
existing configuration contract.
