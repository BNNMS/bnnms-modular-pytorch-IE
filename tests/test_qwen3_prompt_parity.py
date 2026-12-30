"""Regression tests for configurable enable_thinking prompt serialization parity."""

import json
from pathlib import Path

import pytest
import torch

from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession


class _RecordingTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if kwargs.get("enable_thinking") is False:
            return torch.tensor([[1, 2, 151667, 271, 151668, 271]], dtype=torch.long)
        return torch.tensor([[1, 2]], dtype=torch.long)


def _stub_session():
    session = Qwen3InferenceSession.__new__(Qwen3InferenceSession)
    session._tokenizer = _RecordingTokenizer()
    return session


def test_render_chat_prompt_default_omits_enable_thinking():
    session = _stub_session()
    ids = session._render_chat_prompt([{"role": "user", "content": "hi"}])
    assert ids.tolist() == [[1, 2]]
    assert "enable_thinking" not in session._tokenizer.calls[-1][1]


def test_render_chat_prompt_false_passes_enable_thinking():
    session = _stub_session()
    ids = session._render_chat_prompt(
        [{"role": "user", "content": "hi"}], enable_thinking=False
    )
    assert ids.tolist() == [[1, 2, 151667, 271, 151668, 271]]
    assert session._tokenizer.calls[-1][1]["enable_thinking"] is False


def test_render_chat_prompt_rejects_non_bool():
    session = _stub_session()
    with pytest.raises(ValueError, match="enable_thinking must be a boolean or None"):
        session._render_chat_prompt(
            [{"role": "user", "content": "hi"}], enable_thinking="false"
        )


def test_reference_fixture_exact_token_parity_when_local_model_present():
    fixture_path = Path(
        "/mnt/models/projects/bananamilkshakes/bnnms-modular-pytorch-training"
        "/fixtures/qwen3-format4/release-04-t-prompt-parity-reference.json"
    )
    tok_dir = Path("/home/bnnms/Downloads/Models/Qwen/Qwen3-0.6B-Base")
    if not fixture_path.is_file() or not tok_dir.is_dir():
        pytest.skip("Local Qwen3 foundation or parity fixture not present")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    session = Qwen3InferenceSession.__new__(Qwen3InferenceSession)
    session._tokenizer = tokenizer

    for row in fixture["prompts"]:
        got_hist = session._render_chat_prompt(
            row["messages"], enable_thinking=False
        )[0].tolist()
        got_ie = session._render_chat_prompt(row["messages"])[0].tolist()
        assert got_hist == row["historical_input_ids"], f"mismatch for {row['id']}"
        assert got_ie == row["ie_default_input_ids"], f"default mismatch for {row['id']}"
        assert got_hist[len(got_ie) :] == [151667, 271, 151668, 271]
