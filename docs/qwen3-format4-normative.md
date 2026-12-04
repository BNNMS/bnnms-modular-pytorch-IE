> **Public interoperability copy.** The technical contract below is copied from the training-side normative document at `bnnms-modular-pytorch-training/docs/mod-010c-format4-normative.md` (source SHA-256: `e2314e0af2085f7150d0e025dcf9649e4575388b0961dcb8d3bd720663843847`). BNNMS approved the shared format-4 contract and its public redistribution. Only historical approval-status wording and the relative link to this repository’s sanitized fixture derivative differ from the source; no wire-format, validation, identity, arithmetic, dependency, or qualification requirement has changed. A stable public URL for the training-side source is not available in this checkout; add it when available.

# MOD-010C — Normative Qwen3 format-4 contract

**Status:** Approved shared interoperability contract. Format 4 does not change the dense foundation, introduce routing, or change format-3 semantics.

The words **MUST**, **MUST NOT**, **SHOULD**, and **MAY** are normative.

## 1. Verified foundation contract

Format 4 reuses portable foundation identity v1 unchanged. Its exact tokenizer allowlist, in ordering, is:

1. `added_tokens.json`
2. `chat_template.jinja`
3. `chat_template.json`
4. `merges.txt`
5. `sentencepiece.bpe.model`
6. `special_tokens_map.json`
7. `spiece.model`
8. `tokenizer.json`
9. `tokenizer.model`
10. `tokenizer_config.json`
11. `vocab.json`
12. `vocab.txt`

Only present files are included, preserving this order. Training source `src/bnnms_modular_training/qwen3.py` and IE source `src/bananamilkshakes/core/qwen3.py` contain the same tuple.

The identity object has exactly `format`, `architecture`, `model_type`, `config`, `config_sha256`, `weight_files`, `tokenizer_assets`, and `dense_fingerprint`. It has no path. `model_type` is included. Canonical JSON is UTF-8, recursive sorted object keys, compact separators, `ensure_ascii=False`, and `allow_nan=False`; no path or Unicode normalization is applied. The reference `{"b":1,"a":"é"}` becomes `{"a":"é","b":1}` and hashes to `aa58fba8483623bed37c1b02edfccbdd9a53123837c20bfa4cb4049993a2872e`.

Both repositories computed this portable fingerprint for the verified local foundation: `46711486d7bd36d6460726997814fc8741458b07f760ccd4131d46e0531388f4`.

The dense and legacy component tensor fingerprints retain the existing algorithm: sort local tensor names; detach, CPU-transfer and make each tensor contiguous; Safetensors-serialize each one-entry named mapping; append those bytes to one SHA-256 stream. Format-4 namespaces MUST be removed before this algorithm. It MUST NOT be changed.

## 2. Package wire format

A package MUST be a Safetensors file with exactly these string-valued metadata entries:

```text
bnnms.format   = "4"
bnnms.metadata = canonical JSON object
```

No other Safetensors metadata keys are allowed. The external package checksum is not embedded in the package or any executable identity.

The top-level metadata object is closed and MUST contain:

| Field | Type | Rule |
|---|---|---|
| `format` | integer | Exactly `4` |
| `kind` | string | Exactly `typed-component-container` |
| `architecture` | string | Exactly `transformers-qwen3` for this contract |
| `foundation_identity` | object | Exact portable identity v1 object |
| `foundation_identity_fingerprint` | lowercase 64-hex string | Canonical SHA-256 of `foundation_identity` |
| `logical_module_id` | string | Identifier syntax below |
| `components` | array | Nonempty, unique component IDs, canonical order |
| `executable_module_identity_sha256` | lowercase 64-hex string | Recomputed and compared |
| `qualification` | object | Optional; schema in §8 |
| `provenance` | object | Optional; schema in §7 |

Unknown fields, missing required fields, duplicate JSON object keys, invalid UTF-8, non-finite numbers, malformed hashes, unsupported component types or versions, and tensor/layout mismatches MUST be rejected.

### Identifiers

Both logical module IDs and component IDs MUST match `[a-z][a-z0-9_-]{0,63}`. IDs are lowercase ASCII. Paths, dots, whitespace, Unicode, `.` and `..` are invalid. The component tensor namespace is exactly `components.<component_id>`. Duplicate IDs and namespace collisions MUST be rejected before activation.

At runtime, a `(logical_module_id, component_id)` pair MUST have one provider. A different package MAY provide a different component ID under the same logical module. A duplicate provider requires an explicit replacement transaction.

## 3. Component types, tensor keys, and execution

Only these component types are initially supported:

- `qwen3.residual_swiglu_collection`, version `1`
- `qwen3.eos_logit_residual`, version `1`

Each component object is closed and contains exactly `component_id`, `component_type`, `component_type_version`, `tensor_namespace`, `tensor_fingerprint`, `component_identity_sha256`, `dependencies`, and `execution`.

### Residual SwiGLU collection

The existing residual serializer’s local tensor names for every site `S` are exactly:

```text
S.U.weight
S.V.weight
S.D.weight
```

For example, the three keys at layer 3 are `model.layers.3.mlp.down_proj.U.weight`, `model.layers.3.mlp.down_proj.V.weight`, and `model.layers.3.mlp.down_proj.D.weight`. The format-4 equivalents are `components.<component_id>.<local-key>`, for example `components.assistant_residual.model.layers.3.mlp.down_proj.U.weight`. Prefix removal before fingerprinting preserves the legacy tensor fingerprint.

For the seven verified modules, the sites are layers 3, 7, 11, 15, 19, 23, and 27 at `model.layers.<n>.mlp.down_proj`. Each site has input 3072, output 1024, width 64, projection output dtype `torch.bfloat16`; `U` and `V` are `[64,3072]`, `D` is `[1024,64]`, and all parameters are `torch.float32`.

The residual `execution` object is closed and contains:

```json
{
  "sites": [{"name":"model.layers.3.mlp.down_proj","in_features":3072,"out_features":1024,"width":64,"projection_dtype":"torch.bfloat16"}],
  "activation": "silu",
  "operation": "D(silu(U(x))*V(x))",
  "parameter_dtype": "torch.float32",
  "input_conversion": "to_parameter_dtype",
  "delta_conversion": "to_projection_output_dtype_before_add",
  "accumulation": "ascending_logical_module_id_then_component_id_sequential_output_dtype_add"
}
```

The `sites` array is expanded to all sites and sorted by numeric layer, then full site name. All active branches at a shared projection receive the same input. The dense projection output is computed first. Each branch delta is cast to the projection output dtype and added sequentially in that dtype, in ascending logical module ID then component ID. This is the only residual accumulation order.

### EOS-logit residual

Local tensor keys are exactly `vector` (shape `[1024]`) and scalar `bias`, both FP32. Namespaced keys are `components.<component_id>.vector` and `components.<component_id>.bias`.

The closed execution object is:

```json
{
  "hidden_source": "Qwen3Model.norm.last_hidden_state",
  "hidden_dtype": "torch.bfloat16",
  "compute_dtype": "torch.float32",
  "operation": "F.linear(hidden, vector[None,:], bias[None])",
  "vector_dtype": "torch.float32",
  "bias_dtype": "torch.float32",
  "target_token_id": 151645,
  "input_logits_dtype": "torch.bfloat16",
  "output_logits_dtype": "torch.float32",
  "modify_only_target_logit": true
}
```

This preserves the existing behavior: final-normalized hidden state is converted to FP32; the adjustment is computed in FP32; the LM-head logits are cloned as FP32; the adjustment is added only to token 151645; FP32 logits are returned before sampling. The target is `<|im_end|>`, distinct from configured EOS ID 151643 (`<|endoftext|>`). Tied embeddings and LM-head weights MUST remain unchanged.

At most one EOS component may be active. A second activation MUST reject transactionally. Replacement MUST be explicit and atomic; EOS components MUST NOT be summed, prioritized, averaged, or selected by load order.

## 4. Dependencies and activation

Each dependency object contains exactly `logical_module_id`, `component_id`, `component_type`, `component_type_version`, `reference_kind`, `component_identity_sha256`, `tensor_fingerprint`, and `legacy_reference`.

`reference_kind` is either:

- `execution-aware-v1`: a newly authored dependency; `legacy_reference` MUST be null.
- `migrated-legacy-v1`: a dependency carried through validated migration; `legacy_reference` MUST be one supported closed record below.

Supported legacy reference records are:

```json
{"variant":"format2-parent","legacy_format":2,"legacy_parent_module_id":"assistant","legacy_parent_tensor_fingerprint":"<64 lowercase hex>"}
```

```json
{"variant":"format3-parent","legacy_format":3,"legacy_parent_module_id":"assistant","legacy_parent_tensor_fingerprint":"<64 lowercase hex>"}
```

```json
{"variant":"termination-parent-sha256","legacy_format":"bnnms-qwen3-eos-logit-residual-v1","legacy_parent_module_id":"assistant","legacy_reference_type":"parent_module_sha256"}
```

All fields and values are exact. Legacy package paths, source checksums, and source foundation identities belong only in migration provenance, not in these dependency references or executable identity preimages.

Packages are serialization/discovery units, not activation-atomic units. Components are independently addressable. Activation MUST name the exact requested components; activating “all” is an explicit enumeration followed by one transaction. Discovery MAY report dependencies but MUST NOT activate them automatically. Every dependency must be explicitly present and match its logical ID, component ID, type/version, component identity, and tensor fingerprint. Math and Python depend on the assistant residual component, not the whole assistant package.

Missing, ambiguous, cyclic, malformed, or incompatible dependencies MUST reject without changing the prior composition. A required parent cannot be detached while a dependent remains active. EOS replacement validates the new component’s dependency, removes the old EOS and activates the new one in one transaction; the assistant residual stays attached. Failure restores the prior active composition.

## 5. Identity algorithms

All JSON preimages use §1 canonical JSON. Hashes are lowercase SHA-256. A digest field MUST NOT appear in its own preimage.

1. **Foundation identity:** SHA-256 of the complete portable foundation identity v1 object.
2. **Tensor-only fingerprint:** existing sorted per-tensor Safetensors byte algorithm over component-local names; no JSON. Excludes namespace, metadata, package hash, qualification and provenance.
3. **Execution-aware component identity:** SHA-256 of canonical JSON:

   ```json
   {"identity_format":1,"component_type":"...","component_type_version":1,"tensor_fingerprint":"...","execution":{}}
   ```

   `execution` is the complete type-specific object in §3. It excludes IDs, dependencies, namespace, qualification, provenance and package checksum.
4. **Executable module identity:** SHA-256 of canonical JSON:

   ```json
   {"identity_format":1,"architecture":"transformers-qwen3","foundation_identity_fingerprint":"...","logical_module_id":"...","components":[{"component_id":"...","component_identity_sha256":"...","dependencies":[{"logical_module_id":"...","component_id":"...","component_type":"...","component_type_version":1,"reference_kind":"...","component_identity_sha256":"...","tensor_fingerprint":"..."}]}]}
   ```

   Components and dependencies use §3/§4 order. The preimage includes dependency matching semantics (`reference_kind`) and resolved component identity/fingerprint. It excludes `legacy_reference`, source paths/checksums, all other provenance, qualification, tensor namespaces and containing-package checksum.
5. **Active composition identity:** SHA-256 of the same active-component structure as item 4, using only components currently active and their execution-relevant dependency fields. It MUST NOT be derived from complete containing packages or inactive sibling components. Any active-component or execution-relevant dependency change changes this identity.
6. **Package checksum:** SHA-256 of the raw complete Safetensors bytes, external to the package and all preimages.

Changing only termination tensors changes the termination component, executable assistant module identity, active composition identity when attached, and package checksum. It does not change the assistant residual’s legacy tensor fingerprint or component identity. Qualification/provenance edits do not affect executable identities.

## 6. Mixed legacy and format-4 packages

| Package | Current training support | Current IE support observed | Required format-4 path |
|---|---|---|---|
| Format-1 residual | Legacy loader and validation | Recognized | Exact validation, then migration |
| Format-2 residual | Path-sensitive loader; exact parent fingerprint | Recognized; relocated path identity rejects | Validate original foundation and parent, then migrate |
| Format-3 residual | Portable residual-only loader | Recognized and loaded | Normalize as a residual component; preserve local fingerprint |
| Composite assistant v1 | Separate residual/EOS loading path | Inspected package rejected as unsupported composite | Validate both source components and migrate into typed components |
| Format-4 residual or composite | Not implemented before MOD-011 | Not implemented | Implement this contract |

No backend is required to load every historical package directly. Training-side migration may be the supported path. Normalization MUST preserve component-local fingerprints and dependency semantics. Architecture and tensor dimensions alone never establish compatibility. Duplicate active providers MUST reject.

## 7. Migration evidence and checksums

Path-sensitive format-1/2 foundation identities MUST be verified at their original absolute path before portable export. The migration MUST recompute and compare the exact legacy `architecture`, `model_type`, parsed `config`, four file hashes (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`), path, and dense tensor fingerprint. It then computes the portable identity from that validated foundation.

For every old parent reference, migration MUST load the specified parent source package, verify its raw checksum, validate its foundation and dense fingerprint, recompute its tensor schema and local tensor fingerprint, and compare the exact child parent ID/fingerprint. Composite and EOS sources MUST also validate the recorded old parent-package checksum before mapping the dependency to the assistant residual component.

When present, `provenance` is closed and contains exactly:

- `source_package_path`: absolute string
- `source_package_sha256`: lowercase 64-hex
- `source_format`: integer or string format label
- `source_foundation_identity`: exact legacy or portable identity object, or null
- `source_foundation_tensor_fingerprint`: lowercase 64-hex or null
- `validated_portable_foundation_identity_fingerprint`: lowercase 64-hex
- `migration_tool`, `migration_version`: strings
- `component_sources`: array of `{component_id, source_package_path, source_package_sha256, source_format}`
- `parent_validations`: array of `{parent_module_id, source_parent_package_path, source_parent_package_sha256, source_parent_format, source_parent_foundation_identity, source_parent_foundation_tensor_fingerprint, source_parent_tensor_fingerprint}`

Paths and source checksums are evidence only; they are excluded from component, executable-module, and active-composition identity preimages. Migration MUST NOT rewrite an identity to bypass a rejection, change tensors, or overwrite source files. If source foundation or parent evidence cannot be validated, migration MUST fail.

An external `.sha256` sidecar is mandatory when exporting a distribution artifact. Local loading MAY omit it; if present, it MUST be verified. Internal schemas, fingerprints, identities and dependencies are always verified.

## 8. Qualification and reference fixtures

Qualification is not compatibility. `qualification`, if present, contains exactly `status` (`experimental`, `qualified`, `unqualified`), `training_run` (string), and string arrays `evaluation_reports`, `qualified_domains`, `qualified_compositions`, `known_limitations`. It MUST NOT affect executable identities. A successful compatibility check does not imply capability quality. Unknown executable types/versions remain rejected.

The machine-readable fixture collection is [`fixtures/qwen3-format4/reference.json`](../tests/fixtures/qwen3-format4/reference-public.json). It includes full assistant and math metadata examples, both migrated and newly authored dependency examples, computed foundation/component/module/active-composition identity hashes, tensor fingerprints, residual order and EOS arithmetic, malformed input rejection, transactional dependency/EOS cases, qualification invariance, relocation, migration equivalence, and cross-engine tolerances (`atol=0.01`, `rtol=0.001`). Its external SHA-256 sidecar accompanies the fixture. Cached batching remains opt-in.

The fixture’s arithmetic references are:

- Residual addition: BF16 base `1.0`, two sequential BF16 branch deltas `0.00390625`, sorted modules `alpha`, `beta`, output `1.0`.
- EOS: hidden `[1,2]`, vector `[3,4]`, scalar bias `0.5`, logits `[2,5,7]`, target index 1 → FP32 `[2,16.5,7]`.

## 9. Qualification and ownership

Training-side export and migration MUST run CPU validation first. The IE independently implements this contract; it MUST NOT import this Python package. Both sides consume the shared fixture file. Training owns portable export and legacy migration; IE owns its loader/runtime implementation. Format-3 behavior remains unchanged. Intrinsic selectivity remains training-side and has no format-4 runtime behavior.

Required checks include canonical identity recomputation; tensor namespace stripping; exact component and module identity fixtures; no-change residual/eos behavior; strict malformed metadata rejection; dependency closure; transactional attach/detach/replacement; one-EOS limit; active-composition identity/cache invalidation; relocation; migration equivalence; and legacy chat compatibility. Same-backend migration comparison is exact under matched deterministic execution; cross-engine comparison uses `atol=0.01`, `rtol=0.001`.
