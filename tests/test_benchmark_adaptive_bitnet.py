"""Synthetic subprocess reports only. Never load a checkpoint or run kernels."""

import json
from pathlib import Path

import benchmark_adaptive_bitnet as harness
import pytest
import resumable_cases


def _argv(tmp_path):
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "model.safetensors").touch()
    return [
        "--model",
        str(model),
        "--hardware-profile-dir",
        str(tmp_path / "profile"),
        "--native-threads",
        "4",
        "--torch-threads",
        "1",
        "--resumable",
        "--case-timeout",
        "180",
        "--output",
        str(tmp_path / "report.json"),
    ]


def _fake_process(commands, *, fail=False):
    class Process:
        def __init__(self, command, **kwargs):
            commands.append(command)
            self.command = command
            self.returncode = 1 if fail else 0

        def communicate(self, timeout=None):
            assert timeout == 180
            if fail:
                return "synthetic failure", None
            output = Path(
                self.command[self.command.index("--benchmark-result-json") + 1]
            )
            output.write_text(
                json.dumps(
                    {
                        "results": [
                            {
                                "prompt_tokens": 9,
                                "generated_ids": [1, 2, 3, 4],
                                "adaptive_execution": {"status": "synthetic"},
                                "prefill_seconds": 0.1,
                            }
                        ]
                    }
                )
            )
            return '{"synthetic": true}', None

    return Process


def test_documented_command_interleaves_matched_cpu_cases_and_resumes(
    tmp_path, monkeypatch, capsys
):
    commands = []
    monkeypatch.setattr(resumable_cases.subprocess, "Popen", _fake_process(commands))
    argv = _argv(tmp_path)
    assert harness.main(argv + ["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["results"]) == len(commands) == 4
    assert all(row["prompt_tokens"] == 9 for row in report["results"])
    assert all(row["generated_ids"] == [1, 2, 3, 4] for row in report["results"])
    assert all(
        row["status"] == "completed"
        for row in report["qualification"]["case_status"].values()
    )
    for baseline, adaptive in zip(commands[::2], commands[1::2], strict=True):
        assert "run_bitnet.py" in baseline[1]
        for command in (baseline, adaptive):
            assert "--json" in command
            assert command[command.index("--device") + 1] == "cpu"
            assert command[command.index("--max-new-tokens") + 1] == "4"
        assert (
            baseline[baseline.index("--prompt") + 1]
            == adaptive[adaptive.index("--prompt") + 1]
        )
        assert baseline[baseline.index("--backend") + 1] == "packed-avx2-threaded"
        assert baseline[baseline.index("--hardware-profile") + 1] == "off"
        assert baseline[baseline.index("--native-threads") + 1] == "4"
        assert adaptive[adaptive.index("--adaptive-execution") + 1] == "on"
        assert "--native-threads" not in adaptive
        assert "--torch-threads" not in adaptive
    assert (
        harness.main(
            [value if value != "--resumable" else "--resume" for value in argv]
        )
        == 0
    )
    assert len(commands) == 4
    with pytest.raises(SystemExit, match="2"):
        harness.main(
            [value if value != "--resumable" else "--resume" for value in argv]
            + ["--generation-tokens", "5"]
        )


def test_failures_are_persisted_and_retried(tmp_path, monkeypatch):
    commands = []
    argv = _argv(tmp_path)
    monkeypatch.setattr(
        resumable_cases.subprocess, "Popen", _fake_process(commands, fail=True)
    )
    assert harness.main(argv) == 1
    report = json.loads((tmp_path / "report.json").read_text())
    assert all(
        row["status"] == "failed"
        for row in report["qualification"]["case_status"].values()
    )
    monkeypatch.setattr(resumable_cases.subprocess, "Popen", _fake_process(commands))
    assert (
        harness.main(
            [value if value != "--resumable" else "--resume" for value in argv]
        )
        == 0
    )
    assert len(commands) == 8


@pytest.mark.parametrize(
    "extra",
    [
        ["--case-timeout", "0"],
        ["--case-timeout", "nan"],
        ["--prompt-lengths", "8", "8"],
        ["--prompt-lengths", "0"],
        ["--samples", "0"],
        ["--generation-tokens", "0"],
        ["--hardware-profile-budget", "inf"],
        ["--native-threads", "0"],
    ],
)
def test_invalid_options_never_start_workers(tmp_path, monkeypatch, extra):
    def unexpected(**kwargs):
        pytest.fail("invalid arguments started workers")

    monkeypatch.setattr(harness, "run_resumable_cases", unexpected)
    with pytest.raises(SystemExit, match="2"):
        harness.main(_argv(tmp_path) + extra)
