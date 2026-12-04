import json
import re
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from bananamilkshakes.modules.qwen3_discovery import (
    DiscoveryReport,
    resolve_format4_component,
)
from bananamilkshakes.modules.qwen3_format4 import (
    Format4ComponentCandidate,
    _strict_json,
    active_composition_identity,
    canonical_qwen3_json,
    component_identity,
    eos_adjust_logits,
    executable_module_identity,
    tensor_fingerprint,
)
from bananamilkshakes.modules.qwen3_residual import (
    Qwen3ResidualDispatcher,
    ResidualBranch,
    module_execution,
)

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/qwen3-format4/reference-public.json").read_text()
)


def test_public_fixture_redacts_absolute_provenance_paths():
    fixture_path = (
        Path(__file__).parent / "fixtures/qwen3-format4/reference-public.json"
    )
    text = fixture_path.read_text(encoding="utf-8")
    assert "<redacted source path>" in text
    assert not re.search(
        r'"(?:source[^" ]*path|path)":\s*"/(?:home|Users|mnt|tmp)/', text
    )


def test_canonical_json_and_shared_identity_fixtures():
    raw = {"b": 1, "a": "é"}
    assert canonical_qwen3_json(raw) == '{"a":"é","b":1}'.encode()
    assert FIXTURE["portable_foundation_identity_sha256"] == (
        "46711486d7bd36d6460726997814fc8741458b07f760ccd4131d46e0531388f4"
    )


def test_component_and_executable_identities_match_shared_fixtures():
    example = FIXTURE["metadata_examples"]["assistant_composite"]
    for component in example["components"]:
        assert component_identity(component) == component["component_identity_sha256"]
    assert (
        executable_module_identity(example)
        == FIXTURE["executable_module_identity_sha256"]["assistant_composite"]
    )


def test_strict_metadata_json_rejects_duplicate_and_noncanonical_keys():
    with pytest.raises(ValueError, match="Duplicate"):
        _strict_json('{"format":4,"format":4}')
    with pytest.raises(ValueError, match="canonical"):
        _strict_json('{ "format": 4}')


def test_component_local_tensor_fingerprint_is_stable():
    tensors = {"z": torch.tensor([2.0]), "a": torch.tensor([1.0])}
    assert tensor_fingerprint(tensors) == tensor_fingerprint(
        dict(reversed(list(tensors.items())))
    )


def test_eos_fixture_arithmetic_changes_only_target_and_returns_fp32():
    class Component:
        def __init__(self):
            self.component = {"component_type": "qwen3.eos_logit_residual"}
            self.vector = torch.tensor([3.0, 4.0])
            self.bias = torch.tensor(0.5)

    logits = torch.zeros(1, 3, 151646, dtype=torch.bfloat16)
    logits[0, 0, 0] = 2
    logits[0, 0, 151645] = 5
    logits[0, 0, 151644] = 7
    hidden = torch.tensor([[[1.0, 2.0]]], dtype=torch.bfloat16)
    result = eos_adjust_logits(Component(), hidden, logits)
    assert result.dtype is torch.float32
    assert result[0, 0, 0].item() == 2
    assert result[0, 0, 151645].item() == 16.5
    assert result[0, 0, 151644].item() == 7


def test_active_composition_identity_is_order_independent():
    rows = FIXTURE["metadata_examples"]["assistant_composite"]["components"]
    components = [
        {
            "logical_module_id": "assistant",
            "component_id": row["component_id"],
            "component_identity_sha256": row["component_identity_sha256"],
            "dependencies": row["dependencies"],
        }
        for row in rows
    ]
    foundation = FIXTURE["portable_foundation_identity_sha256"]
    result = active_composition_identity(components, foundation)
    assert len(result) == 64
    assert active_composition_identity(components[::-1], foundation) == result


def test_shared_active_composition_preimage_recomputes_updated_identity():
    fixture = FIXTURE["active_composition_identity_fixture"]
    preimage = fixture["canonical_preimage"]
    canonical = canonical_qwen3_json(preimage)
    expected = "a9483cd71865b9df614e0cf5fa35c2cd8068973086d699af074af8a52deed7cb"
    assert canonical.decode("utf-8") == fixture["canonical_preimage_json"]
    assert sha256(canonical).hexdigest() == expected
    assert fixture["expected_sha256"] == expected
    assert FIXTURE["active_composition_identity_sha256"] == expected
    assert (
        active_composition_identity(
            fixture["input_records"], preimage["foundation_identity_fingerprint"]
        )
        == expected
    )


def test_format4_dispatch_is_scoped_to_each_forward_owner():
    owner = object()
    base = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    dispatcher = Qwen3ResidualDispatcher(base, owner)
    first = ResidualBranch(torch.ones(2, 4), torch.ones(2, 4), torch.ones(3, 2))
    second = ResidualBranch(torch.full((2, 4), 2.0), torch.ones(2, 4), torch.ones(3, 2))
    dispatcher.component_branches["first"] = first
    dispatcher.component_branches["second"] = second
    dispatcher._component_branch_keys[(("assistant", "residual"), "first-id")] = "first"
    dispatcher._component_branch_keys[(("math", "residual"), "second-id")] = "second"
    x = torch.ones(1, 2, 4, dtype=torch.bfloat16)
    active = {
        ("assistant", "residual"): "first-id",
        ("math", "residual"): "second-id",
    }

    with (
        torch.inference_mode(),
        module_execution(owner, frozenset(), {("assistant", "residual"): "first-id"}),
    ):
        assistant = dispatcher(x)
    with (
        torch.inference_mode(),
        module_execution(owner, frozenset(), {("math", "residual"): "second-id"}),
    ):
        math = dispatcher(x)
    with torch.inference_mode(), module_execution(owner, frozenset(), active):
        combined = dispatcher(x)
    with torch.inference_mode(), module_execution(owner, frozenset()):
        base_only = dispatcher(x)

    assert not torch.equal(assistant, math)
    assert not torch.equal(combined, assistant)
    assert not torch.equal(combined, math)
    assert torch.equal(base_only, base(x))


def test_active_composition_identity_matches_training_toy_vector():
    component = {
        "logical_module_id": "assistant",
        "component_id": "assistant_residual",
        "component_identity_sha256": "f068ae6c93ecf41d402f4ed4e674595213e0bdaca269227a5ad4f2caf23d5281",
        "tensor_fingerprint": "e36929ff1bc84db9ac941343f44254a5d31740f3c93ce1d76f1f495204295708",
        "dependencies": [],
    }
    assert (
        active_composition_identity(
            [component],
            "a116ccde18a80670742ad6164cf341685e6313f13be0506d57c68104c25afb2b",
        )
        == "14326353c169f46ee0deaa304b8741ffb29023631b83f5e41dcbb648b53c0930"
    )


def test_duplicate_component_providers_require_exact_path(tmp_path):
    candidates = tuple(
        Format4ComponentCandidate(
            path=tmp_path / f"math-{variant}.safetensors",
            logical_module_id="math",
            component_id="math_residual",
            component_type="qwen3.residual_swiglu_collection",
            component_type_version=1,
            component_identity_sha256=f"{digit}" * 64,
            tensor_fingerprint=f"{digit}" * 64,
            dependencies=(),
            parameter_count=12,
            tensor_payload_bytes=48,
            qualification_status="experimental",
        )
        for variant, digit in (("original", "1"), ("selective", "2"))
    )
    report = DiscoveryReport(tmp_path, (), (), candidates)
    with pytest.raises(ValueError, match="Duplicate format-4 provider"):
        resolve_format4_component(report, "math/math_residual")
    assert (
        resolve_format4_component(report, f"math/math_residual={candidates[1].path}")
        == candidates[1]
    )
