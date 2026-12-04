"""Build and exercise the native packed backends on a Windows CPU host."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    sys.path.insert(0, str(root / "src"))
    from cpu_affinity import apply_cpu_affinity, cpu_topology, native_worker_affinities

    report = {
        "platform": platform.platform(),
        "python": sys.version,
        "python_architecture": platform.machine(),
        "compiler": shutil.which("cl"),
        "stages": {},
    }
    try:
        if sys.version_info[:2] not in {(3, 11), (3, 12)}:
            raise RuntimeError("Windows qualification supports Python 3.11 or 3.12")
        import torch

        report["torch"] = torch.__version__
        report["torch_cuda"] = torch.version.cuda
        report["torch_hip"] = torch.version.hip
        topology = cpu_topology()
        report["cpu_topology"] = topology
        if os.name != "nt":
            raise RuntimeError(
                "This qualification entry point must run on native Windows"
            )
        if report["compiler"] is None:
            raise RuntimeError(
                "MSVC cl.exe was not found; use an x64 Visual Studio Developer PowerShell prompt"
            )
        torch.set_num_threads(1)

        from bananamilkshakes.core.bitnet_backend import resolve_backend

        original = topology["available_cpus"]
        if not original:
            raise RuntimeError("Windows reported no CPUs available to this process")
        selected_cpus = original[: min(2, len(original))]
        try:
            effective = apply_cpu_affinity(",".join(map(str, selected_cpus)))
            report["effective_test_affinity"] = effective
            torch.manual_seed(15015)
            ternary = torch.randint(-1, 2, (64, 127), dtype=torch.int8)
            packed = torch.zeros((16, 127), dtype=torch.uint8)
            for row in range(64):
                packed[row % 16] |= (ternary[row] + 1).to(torch.uint8) << (
                    2 * (row // 16)
                )
            inputs = torch.randn((2, 127), dtype=torch.bfloat16)
            scale = torch.ones(1, dtype=torch.bfloat16)
            scalar = resolve_backend("packed-scalar")
            expected = scalar.linear(inputs, packed, 64, scale)
            report["stages"]["scalar_build_and_projection"] = "passed"

            try:
                candidates = [
                    resolve_backend("packed-avx2"),
                    resolve_backend("packed-avx2-tiled"),
                    resolve_backend("packed-avx2-threaded"),
                ]
                for backend in candidates:
                    backend.thread_count = len(effective)
                    actual = backend.linear(inputs, packed, 64, scale)
                    if not torch.equal(expected, actual):
                        raise AssertionError(
                            f"{backend.name} differs from packed-scalar"
                        )
                report["stages"]["avx2_tiled_threaded_equivalence"] = "passed"
                worker_ids = candidates[-1].worker_thread_ids()
                worker_masks = native_worker_affinities(worker_ids)
                report["native_worker_thread_ids"] = worker_ids
                report["native_worker_affinities"] = worker_masks
                if len(effective) == 1:
                    report["stages"]["native_worker_affinity"] = (
                        "skipped: one allowed logical CPU; native pool correctly used no workers"
                    )
                elif not worker_ids or any(
                    mask != effective for mask in worker_masks.values()
                ):
                    raise AssertionError(
                        "Native worker CPU affinity did not match the selected mask"
                    )
                else:
                    report["stages"]["native_worker_affinity"] = "passed"
            except RuntimeError as error:
                if "requires an x86 CPU" not in str(error):
                    raise
                report["stages"]["avx2_tiled_threaded_equivalence"] = (
                    f"skipped: {error}"
                )
                report["stages"]["native_worker_affinity"] = f"skipped: {error}"

            try:
                candidates = [
                    resolve_backend("packed-avx512"),
                    resolve_backend("packed-avx512-threaded"),
                ]
                for backend in candidates:
                    backend.thread_count = len(effective)
                    actual = backend.linear(inputs, packed, 64, scale)
                    if not torch.equal(expected, actual):
                        raise AssertionError(
                            f"{backend.name} differs from packed-scalar"
                        )
                report["stages"]["avx512_vnni_equivalence"] = "passed"
            except RuntimeError as error:
                if "requires x86 AVX-512F" not in str(error):
                    raise
                report["stages"]["avx512_vnni_equivalence"] = f"skipped: {error}"
            report["stages"]["restricted_affinity"] = "passed"
        finally:
            apply_cpu_affinity(",".join(map(str, original)))
            report["restored_affinity"] = cpu_topology()["available_cpus"]

        checkpoint = args.checkpoint or (
            root / ".cache/bitnet/04c3b9ad9361b824064a1f25ea60a8be9599b127"
        )
        if checkpoint.exists():
            with tempfile.TemporaryDirectory() as temporary:
                stats_path = Path(temporary) / "stats.json"
                command = [
                    sys.executable,
                    str(root / "scripts/run_bitnet.py"),
                    "--model",
                    str(checkpoint),
                    "--prompt",
                    "Hello",
                    "--max-new-tokens",
                    "1",
                    "--threads",
                    "1",
                    "--device",
                    "cpu",
                    "--backend",
                    "packed-scalar",
                    "--stats-json",
                    str(stats_path),
                ]
                result = subprocess.run(
                    command,
                    cwd=root,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if result.returncode:
                    raise RuntimeError(result.stderr or result.stdout)
                report["real_checkpoint"] = str(checkpoint)
                report["real_checkpoint_stats"] = json.loads(
                    stats_path.read_text(encoding="utf-8")
                )
                report["stages"]["real_checkpoint_inference"] = "passed"
        else:
            report["real_checkpoint"] = str(checkpoint)
            report["stages"]["real_checkpoint_inference"] = (
                "skipped: checkpoint not present; no download attempted"
            )
        report["status"] = "passed"
    except Exception as error:  # noqa: BLE001 - persist qualification failures in the JSON report.
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": report["status"], "report": str(args.output)}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
