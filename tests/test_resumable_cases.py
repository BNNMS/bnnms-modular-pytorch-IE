import json
import sys
from pathlib import Path

import pytest
import resumable_cases
from resumable_cases import run_resumable_cases


def _case(marker, *, delay=0):
    detail = {
        "backend": "synthetic",
        "prompt_tokens": 8,
        "native_threads": 1,
        "torch_threads": 1,
        "samples": 1,
    }

    def command(output):
        code = (
            "import json,pathlib,sys,time; "
            f"time.sleep({delay}); "
            "pathlib.Path(sys.argv[2]).write_text('ran', encoding='utf-8'); "
            "pathlib.Path(sys.argv[1]).write_text(json.dumps({'results':[{'value':1}]}))"
        )
        return [sys.executable, "-c", code, str(output), str(marker)]

    return {"id": "synthetic-case", "detail": detail, "command": command}


def _run(tmp_path, output, cases, *, resume=False, timeout=None, extra=1):
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "model.safetensors").touch(exist_ok=True)
    return run_resumable_cases(
        root=Path(__file__).resolve().parents[1],
        entrypoint=Path(__file__),
        output=output,
        output_field="results",
        cases=cases,
        configuration={"model": model, "extra": extra},
        resume=resume,
        case_timeout=timeout,
    )


def test_resumable_cases_persist_results_and_skip_completed(tmp_path):
    output, marker = tmp_path / "result.json", tmp_path / "ran"
    _run(tmp_path, output, [_case(marker)])
    report = json.loads(output.read_text())
    assert report["results"][0]["value"] == 1
    assert (
        report["qualification"]["case_status"]["synthetic-case"]["status"]
        == "completed"
    )
    marker.unlink()
    _run(tmp_path, output, [_case(marker)], resume=True)
    assert not marker.exists()


def test_resumable_metadata_aggregates_completed_backends_and_threads(tmp_path):
    output = tmp_path / "result.json"
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").touch()
    cases = []
    for backend, workers in (("avx2", 4), ("lut", 8)):
        case = _case(tmp_path / f"{backend}.marker")
        case["id"] = backend
        case["detail"] = {
            **case["detail"],
            "backend": backend,
            "native_threads": workers,
        }
        cases.append(case)
    run_resumable_cases(
        root=Path(__file__).resolve().parents[1],
        entrypoint=Path(__file__),
        output=output,
        output_field="results",
        cases=cases,
        configuration={"model": model},
    )
    report = json.loads(output.read_text())
    assert report["backends_completed"] == ["avx2", "lut"]
    assert report["thread_configurations_completed"] == [
        {"native_threads": 4, "torch_threads": 1},
        {"native_threads": 8, "torch_threads": 1},
    ]


def test_resumable_cases_reject_incompatible_configuration(tmp_path):
    output, marker = tmp_path / "result.json", tmp_path / "ran"
    _run(tmp_path, output, [_case(marker)])
    with pytest.raises(ValueError, match="Cannot resume"):
        _run(tmp_path, output, [_case(marker)], resume=True, extra=2)


def test_resumable_cases_persist_timeout_and_retry_on_resume(tmp_path):
    output, marker = tmp_path / "result.json", tmp_path / "ran"
    _run(tmp_path, output, [_case(marker, delay=0.15)], timeout=0.01)
    report = json.loads(output.read_text())
    assert (
        report["qualification"]["case_status"]["synthetic-case"]["status"]
        == "timed_out"
    )
    _run(tmp_path, output, [_case(marker)], resume=True)
    assert (
        json.loads(output.read_text())["qualification"]["case_status"][
            "synthetic-case"
        ]["status"]
        == "completed"
    )


def test_resumable_cases_persist_interruption_and_retry(tmp_path, monkeypatch):
    output, marker = tmp_path / "result.json", tmp_path / "ran"

    class InterruptedProcess:
        returncode = None

        def communicate(self, timeout=None):
            raise KeyboardInterrupt

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(
        resumable_cases.subprocess,
        "Popen",
        lambda *args, **kwargs: InterruptedProcess(),
    )
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, output, [_case(marker)])
    report = json.loads(output.read_text())
    assert (
        report["qualification"]["case_status"]["synthetic-case"]["status"]
        == "incomplete"
    )
    monkeypatch.undo()
    _run(tmp_path, output, [_case(marker)], resume=True)
    assert (
        json.loads(output.read_text())["qualification"]["case_status"][
            "synthetic-case"
        ]["status"]
        == "completed"
    )
