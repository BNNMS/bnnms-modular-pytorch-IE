import pytest
from test_qwen3_modules import tiny_model, write_module

from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession
from bananamilkshakes.serving import qwen3_server
from bananamilkshakes.serving.qwen3_server import Qwen3ServingConfig, VirtualModel


def _root(path):
    path.mkdir()
    (path / "config.json").write_text(
        '{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"]}',
        encoding="utf-8",
    )
    (path / "model.safetensors").write_bytes(b"foundation weights")
    (path / "tokenizer.json").write_bytes(b"tokenizer")
    (path / "tokenizer_config.json").write_bytes(b"tokenizer config")
    return path


def _config(root, *, selected=("assistant",)):
    return Qwen3ServingConfig(
        foundation_path=root,
        modules={},
        models=(VirtualModel("qwen3-base", ()),),
        foundation_model_id="qwen3-base",
        discover_modules=True,
        selected_modules=selected,
    )


def _patch_startup(monkeypatch, model, app_factory):
    session = Qwen3InferenceSession(model)
    monkeypatch.setattr(
        Qwen3InferenceSession,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: session),
    )
    monkeypatch.setattr(qwen3_server, "create_app", app_factory)
    return session


def test_server_registers_only_selected_discovered_composition(tmp_path, monkeypatch):
    root = _root(tmp_path / "foundation")
    model = tiny_model()
    (root / "modules").mkdir()
    assistant_path, _ = write_module(
        root / "modules" / "assistant.safetensors", model, "assistant", fmt=2
    )
    other_path, _ = write_module(
        root / "other.safetensors", model, "other", fmt=2, seed=81
    )
    captured = {}

    def app_factory(config, session):
        captured["config"] = config
        captured["session"] = session
        return config

    session = _patch_startup(monkeypatch, model, app_factory)
    config = _config(root)
    app_config = qwen3_server.load_server(config)
    assert app_config.foundation_model_id == "qwen3-base"
    assert [(item.model_id, item.modules) for item in app_config.models] == [
        ("qwen3-base", ()),
        ("qwen3-selected", ("assistant",)),
    ]
    assert app_config.modules == {"assistant": assistant_path.resolve()}
    assert "other" not in app_config.modules
    assert set(session._residency.loaded) == {"assistant"}
    assert other_path.exists()
    session.close()


def test_server_startup_rejects_missing_parent_and_closes_partial_session(
    tmp_path, monkeypatch
):
    root = _root(tmp_path / "foundation")
    (root / "modules").mkdir()
    model = tiny_model()
    write_module(
        root / "modules" / "math.safetensors",
        model,
        "math",
        fmt=2,
        parents=({"module_id": "assistant", "fingerprint": "a" * 64},),
    )
    session = _patch_startup(monkeypatch, model, lambda config, session: object())
    with pytest.raises(
        ValueError, match="Missing dependency|requires explicitly selected parent"
    ):
        qwen3_server.load_server(_config(root, selected=("math",)))
    assert session._closed


def test_server_discovery_configuration_parses_relative_paths_and_keeps_defaults(
    tmp_path,
):
    config_file = tmp_path / "serve.toml"
    config_file.write_text(
        "[server]\n"
        'foundation = "./qwen"\n'
        'foundation_model_id = "qwen3-base"\n'
        "[[models]]\n"
        'id = "qwen3-base"\n'
        "modules = []\n"
        'qualification_status = "foundation"\n'
        "[discovery]\n"
        "enabled = true\n"
        'selected_modules = ["assistant", "math"]\n'
        'startup_model_id = "qwen3-demo"\n'
        "[discovery.legacy_module_ids]\n"
        '"modules/legacy.safetensors" = "legacy"\n'
        "[discovery.resolved_modules]\n"
        'assistant = "modules/assistant.safetensors"\n',
        encoding="utf-8",
    )
    config = qwen3_server.load_config(config_file)
    assert config.discover_modules
    assert config.selected_modules == ("assistant", "math")
    assert config.startup_model_id == "qwen3-demo"
    assert config.legacy_module_ids == {"modules/legacy.safetensors": "legacy"}
    assert config.resolved_modules == {"assistant": "modules/assistant.safetensors"}
    assert config.max_batch_size == 1
    assert config.enable_variable_length_cached_batching is False
