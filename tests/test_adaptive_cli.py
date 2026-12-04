"""Model-free adaptive CLI checks, with profiling workers forbidden."""

import json
import sys

import pytest
from scripts import run_bitnet

from bananamilkshakes.core.bitnet import BitNetConfig
from bananamilkshakes.runtime import hardware_profile as hp


def invoke(monkeypatch, tmp_path, capsys, *options):
    config = BitNetConfig(
        vocab_size=13,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=16,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
    )
    from dataclasses import asdict

    raw = asdict(config) | {
        "model_type": "bitnet",
        "architectures": ["BitNetForCausalLM"],
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": True,
        "quantization_config": {
            "quant_method": "bitnet",
            "linear_class": "autobitlinear",
            "quantization_mode": "offline",
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(raw))
    hardware = {
        "hardware_fingerprint": "synthetic",
        "environment_fingerprint": "env",
        "cpu_environment_fingerprint": "cpu",
        "accelerator_fingerprint": "none",
        "accelerator_environment_fingerprint": "none",
        "cpu": {"logical_processors_available": [0], "runtime_isa": []},
        "memory": {},
        "accelerators": {"status": "not_probed"},
    }
    real_manager = hp.HardwareProfileManager
    monkeypatch.setattr(
        hp,
        "HardwareProfileManager",
        lambda directory: real_manager(
            directory,
            discovery=lambda **kwargs: hardware,
        ),
    )
    monkeypatch.setattr(
        hp, "software_compatibility", lambda **kwargs: {"fingerprint": "sw"}
    )
    import subprocess

    def forbidden(*args, **kwargs):
        pytest.fail("Zero-budget CLI must not launch benchmark workers")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_bitnet.py",
            "--profile-only",
            "--hardware-profile-budget",
            "0",
            "--hardware-profile-dir",
            str(tmp_path / "profile"),
            "--model",
            str(tmp_path),
            *options,
        ],
    )
    run_bitnet.main()
    return capsys.readouterr()


def test_adaptive_is_off_by_default(monkeypatch, tmp_path, capsys):
    captured = invoke(monkeypatch, tmp_path, capsys, "--json")
    assert "adaptive_execution" not in json.loads(captured.out)
    assert captured.err == ""
    assert (
        not (tmp_path / "profile" / "execution-plans.json")
        .read_text()
        .count('"selected"')
    )


@pytest.mark.parametrize("mode", ["--json", "--debug", "human"])
def test_explicit_opt_in_has_clean_reporting_without_workers(
    monkeypatch, tmp_path, capsys, mode
):
    captured = invoke(
        monkeypatch,
        tmp_path,
        capsys,
        "--adaptive-execution",
        "on",
        *([] if mode == "human" else [mode]),
    )
    if mode == "human":
        assert captured.out == ""
        assert (
            "[Planner] Insufficient measurements: 0/16 completed (insufficient measurements). Using existing backend."
            in captured.err
        )
        assert "candidate_evaluations" not in captured.err
    else:
        assert (captured.err if mode == "--json" else captured.out) == ""
        report = json.loads(captured.out if mode == "--json" else captured.err)
        assert report["adaptive_execution"]["status"] == "insufficient"
        assert report["adaptive_execution"]["candidate_evaluations"]


def test_disabled_profiling_never_silently_profiles(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_bitnet.py",
            "--profile-only",
            "--hardware-profile",
            "off",
            "--adaptive-execution",
            "on",
        ],
    )
    with pytest.raises(SystemExit) as error:
        run_bitnet.main()
    assert error.value.code == 2
    assert "require --hardware-profile auto" in capsys.readouterr().err
