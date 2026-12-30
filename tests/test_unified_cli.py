import json
import tomllib

import pytest

from bananamilkshakes import cli


def _args(tmp_path, *argv):
    parser = cli.build_parser()
    args = parser.parse_args(cli._compact([str(tmp_path), *argv]))
    args.model = tmp_path
    return args


def _valid_model(path):
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "max_position_embeddings": 32768,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_compact_flags_equal_conventional_and_preserve_explicit_false(tmp_path):
    compact = _args(
        tmp_path,
        "--serve-9090",
        "--gpu",
        "--np-4",
        "--batch-4",
        "--temp-0.7",
        "--topp-0.95",
        "--modules-assistant,math",
    )
    long = _args(
        tmp_path,
        "--serve",
        "--port",
        "9090",
        "--gpu",
        "--slots",
        "4",
        "--batch-size",
        "4",
        "--temperature",
        "0.7",
        "--top-p",
        "0.95",
        "--modules",
        "assistant,math",
    )
    left = cli._effective({}, compact)
    right = cli._effective({}, long)
    assert {key: item.value for key, item in left.items()} == {
        key: item.value for key, item in right.items()
    }
    empty = _args(tmp_path, "--modules-")
    assert cli._effective({}, empty)["modules.active"].value == []
    disabled = _args(tmp_path, "--no-serve")
    assert (
        cli._effective({"server": {"enabled": True}}, disabled)["server.enabled"].value
        is False
    )
    context = _args(tmp_path, "--ctx-32k")
    assert cli._effective({}, context)["inference.context_size"].value == 32768
    with pytest.raises(ValueError, match="positive integer"):
        cli._effective({}, _args(tmp_path, "--ctx-0"))


def test_model_config_partial_override_and_relative_module_paths(tmp_path):
    args = _args(tmp_path, "--port", "9090")
    raw = {
        "server": {"enabled": True, "port": 8080},
        "sampling": {"temperature": 0.7, "top_p": 0.95},
        "modules": {
            "active": ["assistant"],
            "paths": {"assistant": "modules/assistant.safetensors"},
        },
    }
    values = cli._effective(raw, args)
    assert values["server.enabled"].value is True
    assert values["server.port"].value == 9090
    assert values["server.port"].source == "command line"
    assert values["sampling.temperature"].value == 0.7
    assert values["modules.paths"].value["assistant"] == str(
        (tmp_path / "modules/assistant.safetensors").resolve()
    )
    with pytest.raises(ValueError, match="escapes"):
        cli._effective(
            {"modules": {"paths": {"assistant": "../outside.safetensors"}}},
            args,
        )


def test_invalid_ranges_unknown_settings_and_unsupported_flags_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="positive integer"):
        cli._effective({"server": {"port": 0}}, _args(tmp_path))
    path = tmp_path / "bad.toml"
    path.write_text("[server]\npublic = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown settings"):
        cli._read_config(path, False)
    for unsupported in ("--fa", "--no-fa", "--topk-40"):
        with pytest.raises(ValueError, match="not supported|unsupported"):
            cli._compact([unsupported])
    with pytest.raises(ValueError, match="Context option must use"):
        cli._compact(["--ctx-foo"])
    with pytest.raises(ValueError, match="comma-separated"):
        cli._effective({}, _args(tmp_path, "--modules", "assistant,assistant"))
    with pytest.raises(ValueError, match="cannot exceed"):
        cli._effective({}, _args(tmp_path, "--np-2", "--batch-4"))
    with pytest.raises(ValueError, match="Duplicate option"):
        cli._check_duplicates(["--port", "8080", "--port", "9090"])


def test_config_show_and_atomic_save_do_not_load_model_weights(
    tmp_path, monkeypatch, capsys
):
    model = tmp_path / "Qwen3"
    _valid_model(model)
    monkeypatch.setattr(cli, "_run_chat", lambda *a: pytest.fail("model loaded"))
    monkeypatch.setattr(cli, "_run_server", lambda *a: 0)
    assert cli.main([str(model), "--show-config"]) == 0
    output = capsys.readouterr().out
    assert "built-in default" in output
    assert "inference.context_size = 32768" in output
    assert not (model / "bnnms-ie.toml").exists()
    assert cli.main([str(model), "--ctx-64k", "--show-config"]) == 2
    assert "exceeds the model's native limit" in capsys.readouterr().err
    assert cli.main([str(model), "--serve-8080", "--save-config"]) == 0
    saved = (model / "bnnms-ie.toml").read_text(encoding="utf-8")
    assert "enabled = true" in saved and "port = 8080" in saved
    assert "api_key" not in saved


def test_first_startup_writes_supported_builtin_defaults(tmp_path, monkeypatch):
    model = _valid_model(tmp_path / "Qwen3")
    monkeypatch.setattr(cli, "_run_chat", lambda *a: 0)
    assert cli.main([str(model)]) == 0
    config = tomllib.loads((model / "bnnms-ie.toml").read_text(encoding="utf-8"))
    assert config == {
        "server": {
            "enabled": False,
            "port": 8000,
            "host": "127.0.0.1",
            "max_active_sessions": 2,
            "max_batch_size": 1,
            "max_generation_tokens": 512,
        },
        "inference": {"device": "auto", "context_size": 32768},
        "sampling": {"temperature": 0.0, "top_p": 1.0},
        "modules": {
            "active": [],
            "model_id": "qwen3-selected",
            "paths": {},
            "legacy_module_ids": {},
            "resolved_modules": {},
        },
    }


def test_first_startup_preserves_existing_config_and_cli_overrides_are_ephemeral(
    tmp_path, monkeypatch
):
    model = _valid_model(tmp_path / "Qwen3")
    config_path = model / "bnnms-ie.toml"
    config_path.write_text("[server]\nport = 8123\n", encoding="utf-8")
    before = config_path.read_bytes()
    observed = {}
    monkeypatch.setattr(
        cli,
        "_run_chat",
        lambda _model, values, _args: observed.update(values) or 0,
    )
    assert cli.main([str(model), "--port", "9090", "--temp-0.7"]) == 0
    assert config_path.read_bytes() == before
    assert observed["server.port"].value == 9090
    assert observed["sampling.temperature"].value == 0.7


def test_read_only_model_directory_warns_and_uses_defaults(
    tmp_path, monkeypatch, capsys
):
    model = _valid_model(tmp_path / "Qwen3")
    original_save = cli._save

    def fail_default_create(path, values, *, replace_existing=True):
        if not replace_existing:
            raise PermissionError("read-only model directory")
        return original_save(path, values, replace_existing=replace_existing)

    observed = {}
    monkeypatch.setattr(cli, "_save", fail_default_create)
    monkeypatch.setattr(
        cli,
        "_run_chat",
        lambda _model, values, _args: observed.update(values) or 0,
    )
    assert cli.main([str(model)]) == 0
    assert observed["server.enabled"].value is False
    assert not (model / "bnnms-ie.toml").exists()
    assert "read-only model directory" in capsys.readouterr().err


def test_no_config_bypasses_read_and_first_start_creation(tmp_path, monkeypatch):
    model = _valid_model(tmp_path / "Qwen3")
    config_path = model / "bnnms-ie.toml"
    config_path.write_text("malformed = [", encoding="utf-8")
    observed = {}
    monkeypatch.setattr(
        cli,
        "_run_chat",
        lambda _model, values, _args: observed.update(values) or 0,
    )
    assert cli.main([str(model), "--no-config"]) == 0
    assert observed["server.port"].value == 8000
    assert config_path.read_text(encoding="utf-8") == "malformed = ["


def test_saved_mapping_paths_round_trip_from_model_root(tmp_path):
    args = _args(tmp_path)
    values = cli._effective(
        {
            "modules": {
                "paths": {"assistant": "modules/a.safetensors"},
                "legacy_module_ids": {"modules/legacy.safetensors": "old"},
                "resolved_modules": {"assistant": "modules/a.safetensors"},
            }
        },
        args,
    )
    config = tmp_path / "bnnms-ie.toml"
    cli._save(config, values)
    effective_again = cli._effective(cli._read_config(config, False), args)
    assert effective_again["modules.paths"].value == values["modules.paths"].value
    assert (
        effective_again["modules.legacy_module_ids"].value
        == values["modules.legacy_module_ids"].value
    )
    assert (
        effective_again["modules.resolved_modules"].value
        == values["modules.resolved_modules"].value
    )


def test_model_local_config_does_not_change_portable_foundation_identity(tmp_path):
    from bananamilkshakes.core.qwen3 import portable_qwen3_foundation_identity

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"foundation weights")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    before = portable_qwen3_foundation_identity(tmp_path, "a" * 64)
    (tmp_path / "bnnms-ie.toml").write_text(
        "[sampling]\ntemperature = 0.7\n", encoding="utf-8"
    )
    after = portable_qwen3_foundation_identity(tmp_path, "a" * 64)
    assert before == after


def test_public_binding_needs_runtime_authorization_and_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("BNNMS_API_KEY", "")
    args = _args(tmp_path, "--serve", "--host", "0.0.0.0")
    values = cli._effective({}, args)
    with pytest.raises(ValueError, match="--allow-public"):
        cli._run_server(tmp_path, values, args)
    args = _args(tmp_path, "--serve", "--host", "0.0.0.0", "--allow-public")
    values = cli._effective({}, args)
    with pytest.raises(ValueError, match="BNNMS_API_KEY"):
        cli._run_server(tmp_path, values, args)


def test_server_forwards_legacy_and_duplicate_discovery_mappings(tmp_path, monkeypatch):
    import uvicorn

    import bananamilkshakes.serving.qwen3_server as qwen_server

    args = _args(
        tmp_path,
        "--serve",
        "--modules",
        "assistant",
        "--legacy-module-id",
        "old=modules/legacy.safetensors",
        "--resolve-module",
        "assistant=modules/assistant-v3.safetensors",
    )
    values = cli._effective({}, args)
    captured = {}
    monkeypatch.setattr(qwen_server, "require_remote_auth", lambda *a: None)
    monkeypatch.setattr(
        qwen_server, "load_server", lambda config: captured.setdefault("config", config)
    )
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    assert cli._run_server(tmp_path, values, args) == 0
    config = captured["config"]
    assert config.discover_modules is True
    assert config.selected_modules == ("assistant",)
    assert config.legacy_module_ids == {
        str(tmp_path / "modules/legacy.safetensors"): "old"
    }
    assert config.resolved_modules == {
        "assistant": str(tmp_path / "modules/assistant-v3.safetensors")
    }


def test_no_thinking_forwarded_to_chat_and_rejected_for_server(tmp_path, monkeypatch):
    from bananamilkshakes import qwen3_cli

    captured = {}
    monkeypatch.setattr(qwen3_cli, "main", lambda argv: captured.setdefault("argv", argv) and 0)
    args = _args(tmp_path, "--cpu", "--no-thinking")
    values = cli._effective({}, args)
    values["inference.context_size"] = cli.Setting(64, "test")
    assert cli._run_chat(tmp_path, values, args) == 0
    assert "--no-thinking" in captured["argv"]

    server_args = _args(tmp_path, "--serve", "--no-thinking")
    server_values = cli._effective({}, server_args)
    with pytest.raises(ValueError, match="interactive chat"):
        cli._run_server(tmp_path, server_values, server_args)
