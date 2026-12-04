import json

import pytest
from safetensors import safe_open
from safetensors.torch import save_file
from test_qwen3_modules import tiny_model, write_module
from test_qwen3_portable_identity import _portable_model, _write_v3

from bananamilkshakes.modules import qwen3_discovery as discovery
from bananamilkshakes.modules.qwen3_discovery import (
    discover_qwen3_modules,
    validate_discovered_selection,
)


def _foundation_dir(path):
    path.mkdir()
    (path / "config.json").write_text(
        '{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"]}',
        encoding="utf-8",
    )
    (path / "model.safetensors").write_bytes(b"foundation weights")
    (path / "tokenizer.json").write_bytes(b"tokenizer")
    (path / "tokenizer_config.json").write_bytes(b"tokenizer config")
    return path


def _rewrite(path, update):
    with safe_open(path, framework="pt", device="cpu") as sf:
        info = json.loads(sf.metadata()["checkpoint"])
        names = tuple(sf.keys())
        state = {name: sf.get_tensor(name) for name in names}
    update(info, state)
    save_file(
        state,
        path.with_name(path.stem + "-changed.safetensors"),
        metadata={"checkpoint": json.dumps(info)},
    )
    return path.with_name(path.stem + "-changed.safetensors")


def test_discovers_v1_v2_v3_from_headers_and_excludes_foundation_weights(tmp_path):
    root = _foundation_dir(tmp_path / "foundation")
    (root / "modules").mkdir()
    model = _portable_model()
    v1, _ = write_module(root / "legacy.safetensors", model, "ignored", fmt=1)
    v2, assistant_fp = write_module(
        root / "modules" / "assistant.safetensors", model, "assistant", fmt=2
    )
    v3, _ = _write_v3(
        root / "modules" / "math.safetensors",
        model,
        "math",
        parent={"module_id": "assistant", "fingerprint": assistant_fp},
    )
    report = discover_qwen3_modules(root, model, legacy_id_map={v1: "legacy"})
    assert [row.path for row in report.candidates] == sorted(
        [v1.resolve(), v2.resolve(), v3.resolve()], key=lambda path: path.as_posix()
    )
    by_id = report.by_id()
    assert by_id["legacy"][0].format == 1
    assert by_id["assistant"][0].format == 2
    assert by_id["math"][0].format == 3
    assert all(row.selectable for row in report.candidates)
    assert all(
        row.parameter_count > 0 and row.tensor_payload_bytes > 0
        for row in report.candidates
    )
    assert (
        validate_discovered_selection(report, ["math", "assistant"])[0].module_id
        == "assistant"
    )
    assert (root / "model.safetensors").resolve() not in {
        row.path for row in report.candidates
    }


def test_format1_requires_explicit_id_mapping_and_order_is_deterministic(tmp_path):
    root = _foundation_dir(tmp_path / "foundation")
    model = tiny_model()
    module, _ = write_module(
        root / "suggested-assistant.safetensors", model, "unused", fmt=1
    )
    unmapped = discover_qwen3_modules(root, model)
    row = unmapped.candidates[0]
    assert row.module_id is None
    assert row.suggested_id == "suggested-assistant"
    assert row.status == "requires_explicit_id" and not row.selectable
    mapped = discover_qwen3_modules(root, model, legacy_id_map={module: "assistant"})
    assert mapped.candidates[0].module_id == "assistant"
    assert mapped.candidates[0].selectable


def test_duplicate_ids_are_ambiguous_until_a_path_is_resolved(tmp_path):
    root = _foundation_dir(tmp_path / "foundation")
    (root / "modules").mkdir()
    model = tiny_model()
    first, _ = write_module(root / "one.safetensors", model, "assistant", fmt=2, seed=3)
    second, _ = write_module(
        root / "modules" / "two.safetensors", model, "assistant", fmt=2, seed=4
    )
    report = discover_qwen3_modules(root, model)
    assert all(row.status == "ambiguous" for row in report.by_id()["assistant"])
    with pytest.raises(ValueError, match="Duplicate module ID"):
        validate_discovered_selection(report, ["assistant"])

    resolved = discover_qwen3_modules(
        root, model, resolved_duplicates={"assistant": second}
    )
    statuses = {row.path: row.status for row in resolved.by_id()["assistant"]}
    assert statuses[first.resolve()] == "duplicate_excluded"
    assert statuses[second.resolve()] == "preliminary_compatible"
    assert (
        validate_discovered_selection(resolved, ["assistant"])[0].path
        == second.resolve()
    )


def test_metadata_only_header_inspection_never_reads_tensor_payload(
    tmp_path, monkeypatch
):
    root = _foundation_dir(tmp_path / "foundation")
    model = tiny_model()
    write_module(root / "assistant.safetensors", model, "assistant", fmt=2)
    real_safe_open = discovery.safe_open

    class HeaderOnly:
        def __init__(self, path):
            self._opened = real_safe_open(path, framework="pt", device="cpu")

        def __enter__(self):
            self._opened.__enter__()
            return self

        def __exit__(self, *args):
            return self._opened.__exit__(*args)

        def __getattr__(self, name):
            if name == "get_tensor":
                raise AssertionError(
                    "Discovery attempted to materialize tensor payload"
                )
            return getattr(self._opened, name)

    monkeypatch.setattr(discovery, "safe_open", lambda path, **kwargs: HeaderOnly(path))
    report = discover_qwen3_modules(root, model)
    assert report.candidates[0].module_id == "assistant"


def test_missing_parent_cycles_invalid_specs_and_unsupported_records_are_reported(
    tmp_path,
):
    root = _foundation_dir(tmp_path / "foundation")
    model = tiny_model()
    missing, _ = write_module(
        root / "missing.safetensors",
        model,
        "child",
        fmt=2,
        parents=({"module_id": "absent", "fingerprint": "a" * 64},),
    )
    write_module(
        root / "a.safetensors",
        model,
        "cycle-a",
        fmt=2,
        parents=({"module_id": "cycle-b", "fingerprint": "b" * 64},),
    )
    write_module(
        root / "b.safetensors",
        model,
        "cycle-b",
        fmt=2,
        parents=({"module_id": "cycle-a", "fingerprint": "a" * 64},),
    )
    malformed, _ = write_module(root / "bad.safetensors", model, "bad", fmt=2)
    changed = _rewrite(malformed, lambda info, state: info.update(format=77))
    bad_spec, _ = write_module(root / "spec.safetensors", model, "bad-spec", fmt=2)
    changed_spec = _rewrite(
        bad_spec,
        lambda info, state: info["tensors"].update({"extra": [[1], "torch.float32"]}),
    )
    report = discover_qwen3_modules(root, model)
    status_by_id = {row.module_id: row.status for row in report.candidates}
    assert status_by_id["child"] == "missing_dependency"
    assert status_by_id["cycle-a"] == status_by_id["cycle-b"] == "dependency_cycle"
    assert any(
        issue.path == changed.resolve() and issue.status == "unsupported"
        for issue in report.issues
    )
    assert any(
        issue.path == changed_spec.resolve() and issue.status == "invalid"
        for issue in report.issues
    )
    assert missing.exists()


def test_explicit_registration_conflicts_and_incompatible_foundation_are_not_selectable(
    tmp_path,
):
    root = _foundation_dir(tmp_path / "foundation")
    model = tiny_model()
    path, _ = write_module(root / "assistant.safetensors", model, "assistant", fmt=2)
    conflicting = discover_qwen3_modules(
        root, model, registered_modules={"assistant": "/else/assistant.safetensors"}
    )
    assert conflicting.by_id()["assistant"][0].status == "conflict"

    incompatible_path = _rewrite(
        path,
        lambda info, state: info.update(
            foundation={**info["foundation"], "path": "/other/foundation"}
        ),
    )
    incompatible = discover_qwen3_modules(root, model)
    assert any(
        issue.path == incompatible_path.resolve() and issue.status == "invalid"
        for issue in incompatible.issues
    )
