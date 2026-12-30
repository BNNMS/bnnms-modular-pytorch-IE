"""Bounded real-checkpoint qualification script for RELEASE-03-IE.

Memory-conscious verification on identical token sequences and execution settings:
- Uses SHA-256 digests of dense weights instead of cloning the full BF16 foundation.
- Checks confirmed staged SHA-256 hashes (unless --skip-hash-check).
- Verifies foundation immutability (per-tensor digest + dense fingerprint).
- Verifies dependency enforcement (termination and math require assistant_residual,
  and parent cannot detach while dependents are active).
- Verifies assistant attachment, math attachment, exact assistant-only logit
  restoration after math detachment, exact foundation-only restoration after
  complete detachment, and exact reattachment reproduction.
- Verifies conversation history preservation, KV-cache invalidation, and replay.
- Optionally runs development prompts from demo/prompts.json across compositions
  with greedy uncached decoding.

Requires local user-provided Qwen3-0.6B-Base foundation and format-4 artifacts.
Never downloads weights or mutates checkpoint files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
from pathlib import Path

import torch
from safetensors import safe_open

from bananamilkshakes.core.qwen3 import qwen3_dense_fingerprint
from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession

CONFIRMED_SHA256 = {
    "assistant": "01a077c7630901e6bf3d600efc610614e3ebb744371b2560aed4438703ab8f21",
    "math": "d5453e134f6a05cdef470bf208930088bf11d2f9ff8ecc5a0b9f979e6eeb3120",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_format4_metadata(path: Path) -> dict:
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        metadata = sf.metadata() or {}
    if metadata.get("bnnms.format") != "4":
        raise ValueError(
            f"{path} has bnnms.format={metadata.get('bnnms.format')!r}; expected '4'"
        )
    if "bnnms.metadata" not in metadata:
        raise ValueError(f"{path} is missing bnnms.metadata")
    spec = json.loads(metadata["bnnms.metadata"])
    if not spec.get("components"):
        raise ValueError(f"{path} declares no format-4 components")
    return spec


def hash_dense_weights(model: torch.nn.Module) -> dict[str, str]:
    """Compute SHA-256 digest of each dense parameter without cloning weights."""
    digests: dict[str, str] = {}
    for name, param in model.named_parameters():
        if "bnnms" in name or name.endswith((".U", ".V", ".D")):
            continue
        canonical_name = name.replace(".base.weight", ".weight").replace(
            ".base.bias", ".bias"
        )
        tensor = param.detach()
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        view = tensor.contiguous().view(torch.uint8).numpy()
        digests[canonical_name] = hashlib.sha256(view.tobytes()).hexdigest()
    return digests


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def exact_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def component_sizes(loaded) -> tuple[int, int]:
    params = 0
    nbytes = 0
    for branch in loaded.branches.values():
        for tensor in branch.parameters():
            params += tensor.numel()
            nbytes += tensor.numel() * tensor.element_size()
    for tensor in (loaded.vector, loaded.bias):
        if tensor is not None:
            params += tensor.numel()
            nbytes += tensor.numel() * tensor.element_size()
    return params, nbytes


def load_package_components(session: Qwen3InferenceSession, path: Path) -> list[dict]:
    spec = read_format4_metadata(path)
    records = []
    for comp in spec["components"]:
        component_id = comp["component_id"]
        loaded = session._residency.load_format4_component(path, component_id)
        logical_module_id = loaded.logical_module_id
        param_count, payload_bytes = component_sizes(loaded)
        records.append(
            {
                "key": loaded.key,
                "selector": f"{logical_module_id}/{component_id}",
                "logical_module_id": logical_module_id,
                "component_id": component_id,
                "component_type": loaded.component["component_type"],
                "component_identity_sha256": loaded.component[
                    "component_identity_sha256"
                ],
                "dependencies": [
                    f"{d['logical_module_id']}/{d['component_id']}"
                    for d in loaded.component.get("dependencies", [])
                ],
                "parameter_count": param_count,
                "tensor_payload_bytes": payload_bytes,
                "qualification_status": loaded.qualification_status,
            }
        )
    return records


def peak_rss_mib() -> float:
    # On Linux, ru_maxrss is in KiB.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def run_prompt(
    session: Qwen3InferenceSession, user_prompt: str, max_new_tokens: int
) -> dict:
    session.reset()
    token_ids = session.generate_chat(
        [{"role": "user", "content": user_prompt}],
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        use_cache=False,
        enable_thinking=False,
    )
    text = session.decode_output(token_ids)
    return {
        "generated_tokens": int(token_ids.shape[-1]),
        "output": text,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", required=True, help="Local Qwen3 directory")
    parser.add_argument(
        "--assistant", required=True, help="Path to assistant-composite.f4.safetensors"
    )
    parser.add_argument(
        "--math", required=True, help="Path to math-original.f4.safetensors"
    )
    parser.add_argument("--device", default="cpu", help="cpu (default) or rocm/cuda:0")
    parser.add_argument(
        "--prompt",
        default="Compute (12 × 50). Show brief working, then put the final value on the last line as `Answer: value`.",
        help="Single prompt tokenized once and reused identically across all logit checks.",
    )
    parser.add_argument(
        "--prompts-json",
        help="Optional demo/prompts.json path to run development prompts across compositions.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Max new tokens per development prompt generation (default: 128).",
    )
    parser.add_argument(
        "--skip-hash-check",
        action="store_true",
        help="Skip comparison against RELEASE-03-IE confirmed SHA-256 values.",
    )
    parser.add_argument("--output", help="Optional path to write JSON report.")
    args = parser.parse_args(argv)

    foundation_path = Path(args.foundation).expanduser().resolve()
    assistant_path = Path(args.assistant).expanduser().resolve()
    math_path = Path(args.math).expanduser().resolve()

    assistant_hash = sha256_file(assistant_path)
    math_hash = sha256_file(math_path)
    if not args.skip_hash_check:
        if assistant_hash != CONFIRMED_SHA256["assistant"]:
            raise SystemExit(
                f"Assistant SHA-256 mismatch: {assistant_hash} != {CONFIRMED_SHA256['assistant']}"
            )
        if math_hash != CONFIRMED_SHA256["math"]:
            raise SystemExit(
                f"Math SHA-256 mismatch: {math_hash} != {CONFIRMED_SHA256['math']}"
            )

    report: dict = {
        "schema": "release-03-ie-qualification-v1",
        "device": args.device,
        "foundation_path": str(foundation_path),
        "artifacts": {
            "assistant": {"path": str(assistant_path), "sha256": assistant_hash},
            "math": {"path": str(math_path), "sha256": math_hash},
        },
        "checks": {},
        "development_prompts": [],
    }

    with Qwen3InferenceSession.from_pretrained(
        foundation_path, device=args.device
    ) as session:
        model = session._model
        digests_before = hash_dense_weights(model)
        fp_before = qwen3_dense_fingerprint(model)

        # Tokenize once: all logit comparisons use this exact tensor.
        encoded = session._tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        )
        input_ids = (
            encoded["input_ids"]
            if (isinstance(encoded, dict) or hasattr(encoded, "keys"))
            else encoded
        )
        input_ids = input_ids.to(session.device)
        token_tuple = tuple(int(x) for x in input_ids[0].tolist())
        report["logit_check_prompt"] = args.prompt
        report["logit_check_token_count"] = len(token_tuple)
        report["foundation_fingerprint"] = fp_before

        # 1. Baseline foundation-only logits.
        base_logits = session.forward(input_ids).detach().clone()

        # Load both format-4 packages without activating yet.
        assistant_records = load_package_components(session, assistant_path)
        math_records = load_package_components(session, math_path)
        report["artifacts"]["assistant"]["components"] = [
            {k: v for k, v in r.items() if k != "key"} for r in assistant_records
        ]
        report["artifacts"]["assistant"]["total_parameters"] = sum(
            r["parameter_count"] for r in assistant_records
        )
        report["artifacts"]["math"]["components"] = [
            {k: v for k, v in r.items() if k != "key"} for r in math_records
        ]
        report["artifacts"]["math"]["total_parameters"] = sum(
            r["parameter_count"] for r in math_records
        )

        assistant_keys = [r["key"] for r in assistant_records]
        math_keys = [r["key"] for r in math_records]
        all_records = assistant_records + math_records
        by_selector = {r["selector"]: r for r in all_records}

        # 2. Dependency enforcement check before attaching parents.
        dep_checks = []
        for record in all_records:
            if record["dependencies"]:
                rev_before = session.composition_revision
                active_before = session.active_components
                rejected = False
                error_msg = None
                try:
                    session.activate_format4_component(record["key"])
                except ValueError as exc:
                    rejected = True
                    error_msg = str(exc)
                dep_checks.append(
                    {
                        "component": record["selector"],
                        "requires": record["dependencies"],
                        "rejected_without_parent": rejected,
                        "error": error_msg,
                        "state_preserved": (
                            session.composition_revision == rev_before
                            and session.active_components == active_before
                        ),
                    }
                )
        report["checks"]["dependency_enforcement"] = {
            "status": "checked"
            if dep_checks
            else "not_applicable_no_declared_dependencies",
            "cases": dep_checks,
            "passed": all(
                c["rejected_without_parent"] and c["state_preserved"]
                for c in dep_checks
            ),
        }

        # 3. Attach assistant composite (residual + termination).
        session.replace_active_components(assistant_keys)
        assistant_logits = session.forward(input_ids).detach().clone()
        report["checks"]["assistant_attachment"] = {
            "active_components": [f"{a}/{b}" for a, b, _ in session.active_components],
            "max_abs_diff_vs_base": max_abs_diff(assistant_logits, base_logits),
            "passed": not exact_equal(assistant_logits, base_logits),
        }

        # Check parent cannot be detached while dependent is active.
        parent_rec = by_selector.get("assistant/assistant_residual")
        if parent_rec is not None:
            rev_before = session.composition_revision
            active_before = session.active_components
            rejected_detach = False
            detach_error = None
            try:
                session.deactivate_format4_component(
                    parent_rec["logical_module_id"], parent_rec["component_id"]
                )
            except ValueError as exc:
                rejected_detach = True
                detach_error = str(exc)
            report["checks"]["parent_detach_guard"] = {
                "rejected_while_dependent_active": rejected_detach,
                "error": detach_error,
                "state_preserved": (
                    session.composition_revision == rev_before
                    and session.active_components == active_before
                ),
                "passed": (
                    rejected_detach
                    and session.composition_revision == rev_before
                    and session.active_components == active_before
                ),
            }

        # 4. Attach mathematics (assistant composite + math_residual).
        session.replace_active_components([*assistant_keys, *math_keys])
        both_logits = session.forward(input_ids).detach().clone()
        report["checks"]["math_attachment"] = {
            "active_components": [f"{a}/{b}" for a, b, _ in session.active_components],
            "max_abs_diff_vs_assistant": max_abs_diff(both_logits, assistant_logits),
            "passed": not exact_equal(both_logits, assistant_logits),
        }

        # 5. Detach mathematics -> exact assistant-only restoration.
        session.replace_active_components(assistant_keys)
        restored_assistant_logits = session.forward(input_ids).detach().clone()
        report["checks"]["assistant_logit_restoration"] = {
            "exact_equal": exact_equal(restored_assistant_logits, assistant_logits),
            "max_abs_diff": max_abs_diff(restored_assistant_logits, assistant_logits),
            "passed": exact_equal(restored_assistant_logits, assistant_logits),
        }

        # 6. Detach all -> exact foundation-only restoration.
        session.replace_active_components(())
        restored_base_logits = session.forward(input_ids).detach().clone()
        report["checks"]["foundation_logit_restoration"] = {
            "exact_equal": exact_equal(restored_base_logits, base_logits),
            "max_abs_diff": max_abs_diff(restored_base_logits, base_logits),
            "passed": exact_equal(restored_base_logits, base_logits),
        }

        # 7. Reattach assistant + math -> exact reproduction.
        session.replace_active_components([*assistant_keys, *math_keys])
        reattached_logits = session.forward(input_ids).detach().clone()
        report["checks"]["reattachment"] = {
            "exact_equal": exact_equal(reattached_logits, both_logits),
            "max_abs_diff": max_abs_diff(reattached_logits, both_logits),
            "passed": exact_equal(reattached_logits, both_logits),
        }

        # Free large logit snapshots before generation runs.
        del (
            base_logits,
            assistant_logits,
            both_logits,
            restored_assistant_logits,
            restored_base_logits,
            reattached_logits,
        )

        # 8. History & KV-cache invalidation + replay.
        session.reset()
        session.prefill(input_ids)
        rev_before_switch = session.composition_revision
        history_before = session.conversation_tokens
        cache_valid_before = session.cache_is_valid
        session.replace_active_components(assistant_keys)
        rev_after_switch = session.composition_revision
        cache_valid_after_switch = session.cache_is_valid
        history_after_switch = session.conversation_tokens
        session.replay_history()
        cache_valid_after_replay = session.cache_is_valid
        history_after_replay = session.conversation_tokens
        report["checks"]["history_and_cache"] = {
            "cache_valid_before": cache_valid_before,
            "cache_invalidated_on_switch": not cache_valid_after_switch,
            "revision_incremented": rev_after_switch == rev_before_switch + 1,
            "history_preserved_on_switch": history_after_switch == history_before,
            "cache_valid_after_replay": cache_valid_after_replay,
            "history_preserved_after_replay": history_after_replay == history_before,
            "passed": (
                cache_valid_before
                and not cache_valid_after_switch
                and rev_after_switch == rev_before_switch + 1
                and history_after_switch == history_before
                and cache_valid_after_replay
                and history_after_replay == history_before
            ),
        }

        # 9. Foundation tensor immutability (digest + fingerprint, zero extra clone).
        digests_after = hash_dense_weights(model)
        fp_after = qwen3_dense_fingerprint(model)
        weights_equal = digests_before == digests_after
        report["checks"]["foundation_immutability"] = {
            "tensor_count": len(digests_before),
            "weights_equal": weights_equal,
            "fingerprint_equal": fp_before == fp_after,
            "passed": weights_equal and fp_before == fp_after,
        }

        # 10. Optional development prompts across compositions.
        if args.prompts_json:
            prompts_data = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
            for item in prompts_data["prompts"]:
                row: dict = {
                    "id": item["id"],
                    "category": item["category"],
                    "user_prompt": item["user_prompt"],
                    "reference": item["reference"],
                    "outputs": {},
                }
                if item["category"].startswith("assistant-"):
                    session.replace_active_components(())
                    row["outputs"]["foundation_only"] = run_prompt(
                        session, item["user_prompt"], args.max_new_tokens
                    )
                    session.replace_active_components(assistant_keys)
                    row["outputs"]["assistant_composite"] = run_prompt(
                        session, item["user_prompt"], args.max_new_tokens
                    )
                else:
                    session.replace_active_components(())
                    row["outputs"]["foundation_only"] = run_prompt(
                        session, item["user_prompt"], args.max_new_tokens
                    )
                    session.replace_active_components(assistant_keys)
                    row["outputs"]["assistant_composite"] = run_prompt(
                        session, item["user_prompt"], args.max_new_tokens
                    )
                    session.replace_active_components([*assistant_keys, *math_keys])
                    row["outputs"]["assistant_composite_plus_math"] = run_prompt(
                        session, item["user_prompt"], args.max_new_tokens
                    )
                report["development_prompts"].append(row)

    report["peak_rss_mib"] = peak_rss_mib()
    all_passed = all(check["passed"] for check in report["checks"].values())
    report["all_passed"] = all_passed

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
