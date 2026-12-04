# Native Windows support

## Compatibility audit

The engine and checkpoint code use Python paths and Safetensors APIs and have no Linux-only loader or file-locking dependency. The audit found these platform-specific parts:

- The Linux-only `scripts/qualify_greedy_rocm.sh` and `/proc` checks used for RSS and CPU names do not run on Windows. The benchmark now reports `rss_bytes: null` when `/proc` is absent and uses Python's platform/machine values for the CPU name.
- Existing setup and reproduction examples used `.venv/bin/python`; those remain Linux commands. Use the PowerShell commands below on Windows.
- `torch.cuda` is PyTorch's shared CUDA/HIP namespace. Device selection now checks `torch.version.cuda` for NVIDIA and `torch.version.hip` for AMD ROCm and does not silently change an explicit GPU request to CPU.
- Manifest weight paths are untrusted input. Validation now rejects POSIX absolute paths, Windows drive paths, UNC paths, either style of parent traversal, and resolved symlinks that leave the bundle directory. This is checked across platforms.
- Temporary paths are pytest-managed or caller-selected. Subprocess qualification uses `sys.executable`, argument lists, and `pathlib`; no shell interpolation is used. Safetensors files are still loaded through the same safe APIs and checkpoints are not rewritten.
- There are no signal handlers, explicit Unix permission changes, or lock-file operations in the inference engine. A Linux-only Bash qualification script remains available only for the older ROCm measurement workflow.

## CPU installation and checks (PowerShell)

Python 3.11 or 3.12 is a supported choice for this project and current PyTorch Windows wheels. The virtual environment location below is portable; activation adjusts `python` for the current PowerShell session.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
python scripts/verify_rocm.py --device cpu
python scripts/benchmark_engine.py --device cpu --threads 1
```

The CPU wheel comes from PyTorch's official wheel index. If PowerShell blocks activation, use `python -m venv .venv` and invoke `.venv\Scripts\python.exe` directly, without changing the machine-wide execution policy.

## Optional GPU PyTorch

- **NVIDIA:** create the environment, then choose Windows / Pip / Python / the installed NVIDIA driver-compatible CUDA option in the [official PyTorch selector](https://pytorch.org/get-started/locally/). Install its generated command in place of the CPU PyTorch command above. Check with `python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"` and run `python scripts/verify_rocm.py --device cuda` or benchmark with `--device cuda`.
- **AMD:** Windows support is specific to the combinations in AMD's [Windows compatibility matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html) and [PowerShell PyTorch installation guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html). The current matrix lists Windows 11, PyTorch 2.9, Python 3.12, and supported Radeon families with ROCm 7.2.1 components; AMD says the full ROCm stack is not supported on Windows. With a fresh Python 3.12 environment and AMD's required compatible graphics driver already installed, run the current wheel commands from AMD's page. The present wheel set can be installed into the virtual environment with:

  ```powershell
  python -m pip install --no-cache-dir `
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl `
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl `
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl `
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz
  python -m pip install --no-cache-dir `
    "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"
  python -m pip install -e ".[dev]"
  python -c "import torch; print(torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  python scripts/verify_rocm.py --device rocm
  ```

  Check AMD's page for updated wheel links before installing. Do not reuse a Linux ROCm wheel or assume another GPU is covered.

## Regression entry point and qualification status

Run `./scripts/check.ps1` from the repository root in PowerShell to run tests, captured foundation and adapter parity, and a short CPU benchmark that writes JSON and text reports. GitHub Actions also runs CPU tests and lint on Ubuntu and Windows. The tests cover foundation loading/reference parity, residual and LoRA artifacts, switching, sessions, cache invalidation and decode, input/context validation, fingerprints, benchmark serialization, and cross-platform manifest path rejection.

The reference backend has no native compiler dependency. Selecting a packed BitNet backend on Windows requires an x64 MSVC developer environment (`cl.exe` on `PATH`). The scalar library builds without AVX2 flags; AVX2 libraries use MSVC `/arch:AVX2` and are selected only after CPUID and OS-state checks, following Microsoft's instruction-set guidance ([`/arch` documentation](https://learn.microsoft.com/en-us/cpp/build/reference/arch-x64?view=msvc-160)). DLL exports use `extern "C" __declspec(dllexport)` and are loaded by absolute path through `ctypes.CDLL`; the cache key includes the compiler version and target architecture. MSVC build errors include compiler output and point to the required developer prompt. A load error points to the Microsoft Visual C++ runtime requirement.

Windows `--list-cpus` uses `GetLogicalProcessorInformationEx` for core, package, and SMT sibling maps and limits selectable CPUs to the current process affinity mask and processor group. Process affinity uses `SetProcessAffinityMask`; worker thread masks are read back with `GetThreadGroupAffinity`. Windows affinity is limited to the active processor group because the process-affinity API cannot safely represent a selection across groups. The Windows path is included in CI but has not yet executed in this Linux environment.

To run a standalone native qualification and write a JSON report without downloading a model:

```powershell
.\scripts\qualify_windows.ps1
```

If the official checkpoint is already present locally, it is smoke-tested automatically; otherwise the report records a skip. To specify another local copy:

```powershell
.\scripts\qualify_windows.ps1 -Checkpoint "D:\Models\bitnet" -Output "benchmark-results\windows-native-qualification.json"
```

The report captures Python/PyTorch/compiler versions, CPU topology, restricted affinity and restoration, scalar projection, AVX2 equivalence when the CPU supports it, native worker masks, and optional real-checkpoint CLI statistics.

This implementation environment is Linux. The Windows workflow and PowerShell entry point were added but have not run here; native Windows qualification remains pending until the Windows CI job or a Windows host completes successfully.
