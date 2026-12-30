import argparse
from types import SimpleNamespace

import pytest
import torch
from scripts.run_qwen3 import (
    build_parser,
    execute_command,
    parse_command,
    parse_module_spec,
    resolve_device,
    select_startup_modules,
    validate_args,
)
from test_qwen3_modules import tiny_model, write_module

from bananamilkshakes.modules.qwen3_discovery import SelectionCancelled
from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession


class SessionStub:
    def __init__(self):
        self.active_modules = ()
        self.loaded = {}
        self.history = ()
        self.calls = []
        self.device = torch.device("cpu")
        self.context_limit = 32
        self.composition_revision = 0
        self.cache_is_valid = False
        self.loaded_parameter_bytes = 0
        self.active_parameter_bytes = 0
        self._tokenizer = SimpleNamespace(
            decode=lambda ids, **kwargs: "".join(chr(i) for i in ids if i < 128),
        )

    def list_loaded_modules(self):
        return tuple(self.loaded.values())

    def load_module(self, path, *, module_id):
        row = SimpleNamespace(
            module_id=module_id,
            parameter_count=3,
            tensor_payload_bytes=12,
            dtype=torch.float32,
            device=torch.device("cpu"),
            active=False,
        )
        self.loaded[module_id] = row
        return row

    def activate_module(self, module_id):
        if module_id not in self.loaded:
            raise ValueError(f"Module is not loaded: {module_id}")
        self.active_modules = tuple(sorted(set(self.active_modules) | {module_id}))
        return True

    def deactivate_module(self, module_id):
        if module_id not in self.active_modules:
            raise ValueError(f"Module is not active: {module_id}")
        self.active_modules = tuple(x for x in self.active_modules if x != module_id)
        return True

    def unload_module(self, module_id):
        if module_id in self.active_modules:
            raise ValueError("Deactivate a module before unloading it")
        del self.loaded[module_id]

    def replace_active_modules(self, ids):
        missing = set(ids) - self.loaded.keys()
        if missing:
            raise ValueError(f"Modules are not loaded: {sorted(missing)}")
        self.active_modules = tuple(sorted(ids))
        return True

    def reset(self):
        self.history = ()
        self.calls.append(("reset",))

    @property
    def conversation_tokens(self):
        return self.history

    def generate_chat(self, messages, **options):
        self.calls.append(("first", messages, options["use_cache"]))
        self.history = (10,)
        options["on_token"](65)

    def continue_chat(self, message, **options):
        self.calls.append(("next", message, options["use_cache"]))
        self.history += (11,)
        options["on_token"](66)


def test_cli_argument_and_device_validation():
    parser = build_parser()
    assert parser.parse_args([]).model is None
    args = parser.parse_args(
        [
            "--device",
            "rocm:0",
            "--module",
            "assistant=/tmp/a.safetensors",
            "--activate",
            "assistant",
        ]
    )
    assert validate_args(parser, args) == [("assistant", "/tmp/a.safetensors")]
    assert resolve_device("rocm:0").type == "cuda" if torch.version.hip else True
    with pytest.raises(ValueError, match="device must"):
        resolve_device("gpu")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_module_spec("missing-separator")
    with pytest.raises(SystemExit):
        validate_args(parser, parser.parse_args(["--max-new-tokens", "-1"]))


def test_discovery_flags_require_discovery_and_conflict_with_explicit_paths():
    parser = build_parser()
    with pytest.raises(SystemExit):
        validate_args(parser, parser.parse_args(["--select-module", "assistant"]))
    with pytest.raises(SystemExit):
        validate_args(
            parser,
            parser.parse_args(
                ["--discover-modules", "--module", "assistant=/tmp/a.safetensors"]
            ),
        )
    assert (
        validate_args(
            parser,
            parser.parse_args(["--discover-modules", "--select-module", "assistant"]),
        )
        == []
    )


def test_noninteractive_discovery_selects_only_requested_modules_and_empty_base(
    tmp_path,
):
    model_dir = tmp_path / "foundation"
    model_dir.mkdir()
    model = tiny_model()
    write_module(model_dir / "assistant.safetensors", model, "assistant", fmt=2)
    session = Qwen3InferenceSession(model)
    args = build_parser().parse_args(
        [
            "--model",
            str(model_dir),
            "--discover-modules",
            "--select-module",
            "assistant",
        ]
    )
    assert select_startup_modules(session, args, out=lambda _: None) == ("assistant",)
    assert session.active_modules == ("assistant",)
    session.close()

    base_session = Qwen3InferenceSession(tiny_model())
    base_args = build_parser().parse_args(
        ["--model", str(model_dir), "--discover-modules"]
    )
    assert select_startup_modules(base_session, base_args, out=lambda _: None) == ()
    assert base_session.active_modules == ()
    assert base_session.list_loaded_modules() == ()
    base_session.close()


def test_interactive_selection_corrects_missing_parent_and_can_cancel(tmp_path):
    model_dir = tmp_path / "foundation"
    model_dir.mkdir()
    model = tiny_model()
    _assistant_path, assistant_fp = write_module(
        model_dir / "assistant.safetensors", model, "assistant", fmt=2
    )
    write_module(
        model_dir / "math.safetensors",
        model,
        "math",
        fmt=2,
        parents=({"module_id": "assistant", "fingerprint": assistant_fp},),
    )
    session = Qwen3InferenceSession(model)
    lines = iter(["math", "assistant math"])
    messages = []
    args = build_parser().parse_args(["--model", str(model_dir), "--module-ask"])
    selected = select_startup_modules(
        session, args, input_fn=lambda _: next(lines), out=messages.append
    )
    assert set(selected) == {"assistant", "math"}
    assert session.active_modules == ("assistant", "math")
    assert any("requires explicitly selected parent" in line for line in messages)
    session.close()

    cancel_session = Qwen3InferenceSession(tiny_model())
    with pytest.raises(SelectionCancelled, match="cancelled"):
        select_startup_modules(
            cancel_session,
            args,
            input_fn=lambda _: "q",
            out=lambda _: None,
        )
    cancel_session.close()


def test_module_ask_without_terminal_fails_before_loading(monkeypatch, capsys):
    from scripts import run_qwen3

    class NonTerminal:
        def isatty(self):
            return False

    monkeypatch.setattr(run_qwen3.sys, "stdin", NonTerminal())
    with pytest.raises(SystemExit):
        run_qwen3.main(["--module-ask"])
    assert "requires an interactive" in capsys.readouterr().err


def test_command_parser_handles_quoted_paths_and_rejects_bad_syntax():
    assert parse_command('/load assistant "/tmp/module with spaces.safetensors"') == (
        "/load",
        ["assistant", "/tmp/module with spaces.safetensors"],
    )
    assert parse_command("what is this") is None
    with pytest.raises(ValueError):
        parse_command('/load "unfinished')


def test_module_commands_and_atomic_composition_listing():
    session = SessionStub()
    output = []
    say = output.append
    execute_command(session, "/load assistant /tmp/a.safetensors", out=say)
    execute_command(session, "/module assistant", out=say)
    assert session.active_modules == ("assistant",)
    execute_command(session, "/module off assistant", out=say)
    assert session.active_modules == ()
    execute_command(session, "/composition assistant", out=say)
    assert session.active_modules == ("assistant",)
    assert execute_command(session, "/modules", out=say) is False
    assert any("assistant: loaded" in line for line in output)
    with pytest.raises(ValueError, match="not loaded"):
        execute_command(session, "/composition missing", out=say)
    assert session.active_modules == ("assistant",)
    assert execute_command(session, "/exit", out=say) is True
    with pytest.raises(ValueError, match="Unknown command"):
        execute_command(session, "/not-a-command", out=say)


def test_reset_retains_modules_and_active_composition():
    session = SessionStub()
    session.load_module("/tmp/a", module_id="assistant")
    session.activate_module("assistant")
    session.history = (1, 2, 3)
    execute_command(session, "/reset", out=lambda _: None)
    assert session.history == ()
    assert session.active_modules == ("assistant",)
    assert "assistant" in session.loaded


def test_interactive_multiturn_module_switch_and_reset(capsys):
    from scripts.run_qwen3 import interactive

    session = SessionStub()
    session.load_module("/tmp/a", module_id="assistant")
    lines = iter(
        [
            "/module assistant",
            "first question",
            "/module off assistant",
            "second question",
            "/reset",
            "/exit",
        ]
    )
    messages = []
    interactive(
        session,
        build_parser().parse_args([]),
        input_fn=lambda _: next(lines),
        out=messages.append,
    )
    assert [call[0] for call in session.calls if call[0] in {"first", "next"}] == [
        "first",
        "next",
    ]
    assert session.calls[-1] == ("reset",)
    assert session.active_modules == ()
    assert "Execution mode: uncached" in messages[0]
    assert any(line.startswith("Foundation:") for line in messages)
    assert "Device: cpu" in messages
    assert "Active modules: none" in messages
    assert any("conversational behavior is not guaranteed" in line for line in messages)
    assert capsys.readouterr().out.endswith("A\nB\n")


def test_list_shows_discovered_residency_and_module_command_loads_without_restart(
    tmp_path,
):
    from bananamilkshakes.modules.qwen3_discovery import discover_qwen3_modules

    root = tmp_path / "foundation"
    root.mkdir()
    model = tiny_model()
    write_module(root / "assistant.safetensors", model, "assistant", fmt=2)
    session = Qwen3InferenceSession(model)
    session._history.extend((7, 8, 9))
    report = discover_qwen3_modules(root, model)
    output = []

    execute_command(session, "/list", discovery_report=report, out=output.append)
    assert any("assistant: inactive, unloaded" in line for line in output)
    assert session.list_loaded_modules() == ()

    revision = session.composition_revision
    execute_command(
        session, "/module assistant", discovery_report=report, out=output.append
    )
    assert session.active_modules == ("assistant",)
    assert session.composition_revision == revision + 1
    assert session.conversation_tokens == (7, 8, 9)
    execute_command(session, "/list", discovery_report=report, out=output.append)
    assert any("assistant: active, loaded" in line for line in output)
    session.close()


def test_discovered_dependent_requires_active_exact_parent_without_state_change(
    tmp_path,
):
    from bananamilkshakes.modules.qwen3_discovery import discover_qwen3_modules

    root = tmp_path / "foundation"
    root.mkdir()
    model = tiny_model()
    _parent, parent_fp = write_module(
        root / "assistant.safetensors", model, "assistant", fmt=2
    )
    write_module(
        root / "math.safetensors",
        model,
        "math",
        fmt=2,
        parents=({"module_id": "assistant", "fingerprint": parent_fp},),
    )
    session = Qwen3InferenceSession(model)
    session._history.extend((4, 5))
    revision = session.composition_revision
    report = discover_qwen3_modules(root, model)
    with pytest.raises(ValueError, match="requires exact active parent 'assistant'"):
        execute_command(
            session, "/module math", discovery_report=report, out=lambda _: None
        )
    assert session.active_modules == ()
    assert session.list_loaded_modules() == ()
    assert session.composition_revision == revision
    assert session.conversation_tokens == (4, 5)
    session.close()


def test_interactive_no_thinking_reaches_initial_and_subsequent_turns():
    from bananamilkshakes.qwen3_cli import build_parser, interactive

    seen = []

    class FakeSession:
        device = torch.device("cpu")
        active_modules = ()
        active_components = ()
        context_limit = 64
        _tokenizer = type(
            "Tok", (), {"decode": lambda self, ids, **kw: ""}
        )()

        def __init__(self):
            self.conversation_tokens = ()

        def generate_chat(self, messages, **kwargs):
            seen.append(("generate_chat", kwargs))
            self.conversation_tokens = (1, 2, 3)

        def continue_chat(self, message, **kwargs):
            seen.append(("continue_chat", kwargs))
            self.conversation_tokens = (1, 2, 3, 4, 5)

    for flag, expected in (([], None), (["--no-thinking"], False)):
        seen.clear()
        args = build_parser().parse_args(["--model", "m", *flag])
        turns = iter(["first", "second", "/exit"])
        interactive(
            FakeSession(),
            args,
            input_fn=lambda _, it=turns: next(it),
            out=lambda _: None,
        )
        assert [name for name, _ in seen] == ["generate_chat", "continue_chat"]
        for _, kwargs in seen:
            if expected is None:
                assert "enable_thinking" not in kwargs
            else:
                assert kwargs["enable_thinking"] is False
