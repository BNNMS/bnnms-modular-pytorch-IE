"""Atomic, resumable subprocess cases for BitNet qualification scripts."""

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _software_identity(root, entrypoint):
    paths = [
        Path(entrypoint),
        root / "scripts" / "resumable_cases.py",
        root / "scripts" / "bitnet_threads.py",
        root / "scripts" / "cpu_affinity.py",
        root / "scripts" / "verify_rocm.py",
        root / "scripts" / "run_bitnet.py",
        root / "src/bananamilkshakes/core/bitnet.py",
        root / "src/bananamilkshakes/core/bitnet_backend.py",
        root / "src/bananamilkshakes/runtime/inference.py",
        *sorted((root / "native").glob("*.cpp")),
        *sorted((root / "native").glob("*.hpp")),
    ]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    packages = {}
    for name in ("torch", "transformers", "safetensors", "tokenizers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "source_sha256": digest.hexdigest(),
        "python": sys.version,
        "platform": sys.platform,
        "packages": packages,
    }


def _checkpoint_identity(model_path):
    model_path = Path(model_path)
    weights = model_path / "model.safetensors" if model_path.is_dir() else model_path
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    actual_hash = digest.hexdigest()
    return {
        "path": str(model_path.resolve()),
        "revision": "04c3b9ad9361b824064a1f25ea60a8be9599b127",
        "weights_sha256": actual_hash,
    }


def _atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def run_resumable_cases(
    *,
    root,
    entrypoint,
    output,
    output_field,
    cases,
    configuration,
    resume=False,
    case_timeout=None,
    total_timeout=None,
):
    """Run one child process per case and atomically save each case result."""
    root, output, entrypoint = Path(root), Path(output), Path(entrypoint)
    if case_timeout is not None and case_timeout <= 0:
        raise ValueError("Per-case timeout must be a positive number of seconds")
    if total_timeout is not None and total_timeout <= 0:
        raise ValueError("Total run timeout must be a positive number of seconds")
    configuration = {
        "run": json.loads(_canonical(configuration)),
        "cases": [{"id": case["id"], "detail": case["detail"]} for case in cases],
        "checkpoint": _checkpoint_identity(configuration["model"]),
        "software": _software_identity(root, entrypoint),
    }
    identity = hashlib.sha256(_canonical(configuration).encode()).hexdigest()
    if output.exists():
        if not resume:
            raise ValueError(
                f"Output already exists: {output}; pass --resume to continue it"
            )
        previous = json.loads(output.read_text(encoding="utf-8"))
        metadata = previous.get("qualification", {})
        if metadata.get("identity") != identity:
            raise ValueError(
                "Cannot resume: checkpoint, backend/thread/prompt configuration, or software identity differs; use a new output path"
            )
        statuses = metadata.get("case_status", {})
        results = {
            row["case_id"]: row
            for row in previous.get(output_field, [])
            if "case_id" in row
        }
        root_metadata = {
            key: value
            for key, value in previous.items()
            if key not in {output_field, "qualification"}
        }
    else:
        statuses = {}
        results = {}
        root_metadata = {}
    for case in cases:
        statuses.setdefault(
            case["id"], {"status": "incomplete", "detail": case["detail"]}
        )

    def save():
        report = dict(root_metadata)
        report[output_field] = [
            results[case["id"]] for case in cases if case["id"] in results
        ]
        completed_details = [
            statuses[case["id"]]["detail"]
            for case in cases
            if statuses[case["id"]].get("status") == "completed"
        ]
        backends = sorted(
            {
                detail[key]
                for detail in completed_details
                for key in ("backend", "decode_backend")
                if detail.get(key) is not None
            }
        )
        thread_configurations = sorted(
            {
                (detail.get("native_threads"), detail.get("torch_threads"))
                for detail in completed_details
                if detail.get("native_threads") is not None
                or detail.get("torch_threads") is not None
            }
        )
        if backends:
            report["backends_completed"] = backends
            if "cpu_backends" in report:
                report["cpu_backends"] = backends
        if thread_configurations:
            report["thread_configurations_completed"] = [
                {"native_threads": native, "torch_threads": torch}
                for native, torch in thread_configurations
            ]
            if "thread_configurations" in report:
                report["thread_configurations"] = report[
                    "thread_configurations_completed"
                ]
            if "native_threads" in report:
                values = sorted({native for native, _ in thread_configurations})
                report["native_threads"] = values[0] if len(values) == 1 else values
            if "torch_threads" in report:
                values = sorted({torch for _, torch in thread_configurations})
                report["torch_threads"] = values[0] if len(values) == 1 else values
        if any("greedy_match" in row for row in report[output_field]):
            report["all_greedy_tokens_match"] = all(
                row.get("greedy_match", True) for row in report[output_field]
            )
        report["qualification"] = {
            "identity": identity,
            "configuration": configuration,
            "case_timeout_seconds": case_timeout,
            "total_timeout_seconds": total_timeout,
            "case_status": statuses,
        }
        _atomic_write(output, report)

    save()
    prior_durations = [
        record["duration_seconds"]
        for record in statuses.values()
        if record.get("status") == "completed"
        and record.get("duration_seconds") is not None
    ]
    total = len(cases)
    run_started = time.monotonic()
    for index, case in enumerate(cases, 1):
        case_id = case["id"]
        process = None
        if statuses[case_id].get("status") == "completed":
            continue
        detail = case["detail"]
        remaining = (
            None
            if total_timeout is None
            else total_timeout - (time.monotonic() - run_started)
        )
        if remaining is not None and remaining <= 0:
            statuses[case_id] = {
                "status": "budget_exhausted",
                "detail": detail,
                "attempt": statuses[case_id].get("attempt", 0),
                "error": "Total run budget expired before this case started",
            }
            save()
            break
        eta = (
            sum(prior_durations) / len(prior_durations) * (total - index + 1)
            if len(prior_durations) >= 2
            else None
        )
        progress = (
            f"case {index}/{total} backend={detail.get('backend', '?')} "
            f"prompt={detail.get('prompt_tokens', '?')} "
            f"native={detail.get('native_threads', '?')} "
            f"torch={detail.get('torch_threads', '?')} "
            f"sample=1/{detail.get('samples', 1)} "
        )
        print(
            progress + (f"eta={eta:.1f}s" if eta is not None else "eta=pending"),
            file=sys.stderr,
            flush=True,
        )
        started = time.monotonic()
        statuses[case_id] = {
            "status": "incomplete",
            "detail": detail,
            "attempt": statuses[case_id].get("attempt", 0) + 1,
            "started_unix_seconds": time.time(),
        }
        save()
        try:
            with tempfile.TemporaryDirectory(
                prefix=".bitnet-case-", dir=output.parent
            ) as temporary:
                child_output = Path(temporary) / "result.json"
                command = case["command"](child_output)
                process = subprocess.Popen(
                    command,
                    cwd=root,
                    stdout=subprocess.PIPE,
                    stderr=None,
                    text=True,
                )
                try:
                    effective_timeout = case_timeout
                    if remaining is not None:
                        effective_timeout = (
                            remaining
                            if effective_timeout is None
                            else min(effective_timeout, remaining)
                        )
                    stdout, _ = process.communicate(timeout=effective_timeout)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        stdout, _ = process.communicate(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        stdout, _ = process.communicate()
                    duration = time.monotonic() - started
                    budget_expired = (
                        remaining is not None
                        and time.monotonic() - run_started >= total_timeout
                    )
                    statuses[case_id].update(
                        status="budget_exhausted" if budget_expired else "timed_out",
                        duration_seconds=duration,
                        error=(
                            "Total run budget expired during this case"
                            if budget_expired
                            else f"Case exceeded {case_timeout} seconds"
                        ),
                    )
                    save()
                    prior_durations.append(duration)
                    if budget_expired:
                        break
                    continue
                if process.returncode:
                    detail_text = (
                        stdout or f"worker exited with status {process.returncode}"
                    )
                    status = (
                        "timed_out"
                        if process.returncode == 124
                        else "skipped"
                        if any(
                            phrase in detail_text
                            for phrase in (
                                "requires x86",
                                "unavailable",
                                "not supported",
                            )
                        )
                        else "failed"
                    )
                    statuses[case_id].update(
                        status=status,
                        duration_seconds=time.monotonic() - started,
                        error=detail_text[-4000:],
                    )
                    save()
                    continue
                worker_report = json.loads(child_output.read_text(encoding="utf-8"))
                rows = worker_report.get(output_field, [])
                if len(rows) != 1:
                    raise ValueError(
                        f"Worker returned {len(rows)} {output_field}; expected one case"
                    )
                if not root_metadata:
                    root_metadata = {
                        key: value
                        for key, value in worker_report.items()
                        if key not in {output_field, "qualification"}
                    }
                row = dict(rows[0])
                row["case_id"] = case_id
                results[case_id] = row
                duration = time.monotonic() - started
                statuses[case_id].update(status="completed", duration_seconds=duration)
                prior_durations.append(duration)
                save()
        except KeyboardInterrupt:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            statuses[case_id].update(
                status="incomplete",
                duration_seconds=time.monotonic() - started,
                error="Interrupted by user; safe to resume",
            )
            save()
            raise
        except Exception as error:  # noqa: BLE001 - persist unexpected failures per case.
            statuses[case_id].update(
                status="failed",
                duration_seconds=time.monotonic() - started,
                error=str(error),
            )
            save()
    save()
    counts = {}
    for record in statuses.values():
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    print(f"qualification saved to {output}: {counts}", file=sys.stderr, flush=True)
