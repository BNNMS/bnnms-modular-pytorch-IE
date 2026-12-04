"""Optional native packed BitLinear execution backends."""

import ctypes
import os
import platform
import shutil
import subprocess
import sys
import threading
import uuid
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[3]
SCALAR_SOURCE = ROOT / "native" / "bitnet_packed_scalar.cpp"
AVX2_SOURCE = ROOT / "native" / "bitnet_packed_avx2.cpp"
TILED_SOURCE = ROOT / "native" / "bitnet_packed_avx2_tiled.cpp"
INT32_AVX2_SOURCE = ROOT / "native" / "bitnet_packed_avx2_int32.cpp"
AVX512_SOURCE = ROOT / "native" / "bitnet_packed_avx512_vnni.cpp"
LUT_SOURCE = ROOT / "native" / "bitnet_packed_lut.cpp"
LUT_SHARED_SOURCE = ROOT / "native" / "bitnet_packed_lut_shared.cpp"
THREAD_POOL_HEADER = ROOT / "native" / "bitnet_thread_pool.hpp"


def _compiler():
    if os.name == "nt":
        name = shutil.which("cl")
    else:
        name = next(
            (
                path
                for candidate in ("c++", "clang++", "g++")
                if (path := shutil.which(candidate))
            ),
            None,
        )
    if name is None:
        if os.name == "nt":
            raise RuntimeError(
                "Native BitNet backends require MSVC. Open an x64 Native Tools or Developer PowerShell prompt and retry; the reference backend does not require a compiler."
            )
        raise RuntimeError(
            "Native BitNet backends require GCC or Clang; the reference backend does not require a compiler."
        )
    return name


def _compiler_flags(flavor):
    if os.name == "nt":
        flags = ["/nologo", "/O2", "/EHsc", "/std:c++17", "/LD"]
        if flavor.startswith("avx2"):
            flags.append("/arch:AVX2")
        if flavor.startswith("avx512"):
            flags.append("/arch:AVX512")
        return flags
    flags = ["-O3", "-std=c++17", "-shared"]
    flags.append("-dynamiclib" if sys.platform == "darwin" else "-fPIC")
    if flavor.startswith("avx2"):
        flags.append("-mavx2")
    if flavor.startswith("avx512"):
        flags.extend(("-mavx512f", "-mavx512vnni"))
    if sys.platform != "darwin":
        flags.append("-pthread")
    return flags


def _library(source, flavor):
    compiler = _compiler()
    version = subprocess.run(
        [compiler, "/Bv"] if os.name == "nt" else [compiler, "--version"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    suffix = (
        ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    )
    flags = _compiler_flags(flavor)
    key = sha256(
        source.read_bytes()
        + (
            THREAD_POOL_HEADER.read_bytes()
            if flavor in {"avx2_tiled", "avx2_int32"}
            or flavor.startswith(("avx512", "lut"))
            else b""
        )
        + compiler.encode()
        + " ".join(flags).encode()
        + version.stdout.encode(errors="replace")
        + version.stderr.encode(errors="replace")
        + flavor.encode()
        + sys.platform.encode()
        + platform.machine().encode()
    ).hexdigest()[:16]
    build_dir = ROOT / ".cache" / "native-bitnet" / key
    build_dir.mkdir(parents=True, exist_ok=True)
    target = build_dir / f"bitnet_{flavor}{suffix}"
    if target.exists():
        return target
    temporary_target = target.with_name(
        f"{target.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp{target.suffix}"
    )
    if os.name == "nt":
        command = [compiler, *flags]
        command.extend([str(source), f"/Fe:{temporary_target}"])
    else:
        command = [compiler, *flags, str(source), "-o", str(temporary_target)]
    result = subprocess.run(
        command,
        check=False,
        cwd=build_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        temporary_target.unlink(missing_ok=True)
        temporary_target.with_suffix(".lib").unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not compile the packed-{flavor} backend with {compiler}. "
            "On Windows, use an x64 MSVC Developer prompt; on Linux, use GCC or Clang. "
            f"Compiler output:\n{result.stderr or result.stdout}"
        )
    os.replace(temporary_target, target)
    if os.name == "nt":
        temporary_target.with_suffix(".lib").unlink(missing_ok=True)
    return target


def _configure(function, *, tiled=False, lut=False, shared=False, int32=False):
    arguments = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    if int32:
        arguments.extend(
            [
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_size_t),
            ]
        )
    if tiled:
        arguments.extend(
            [
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_size_t),
            ]
        )
    if lut:
        arguments.extend(
            [
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
            ]
        )
    if shared:
        arguments = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            *([ctypes.POINTER(ctypes.c_int64)] * 5),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
    function.argtypes = arguments
    function.restype = ctypes.c_int
    return function


def _load_library(path):
    try:
        return ctypes.CDLL(str(path))
    except OSError as error:
        hint = (
            "Ensure the matching Microsoft Visual C++ runtime is available."
            if os.name == "nt"
            else "Check the shared-library dependencies and permissions."
        )
        raise RuntimeError(
            f"Could not load native BitNet library {path}: {error}. {hint}"
        ) from error


class PackedCPUBackend:
    supports_shared_activation_quantization = True

    def __init__(
        self,
        name,
        function,
        *,
        tiled=False,
        threaded=False,
        worker_ids=None,
        lut=False,
        shared=False,
        preindexed=False,
        preindex_function=None,
        int32=False,
    ):
        self.name = name
        self.tiled = tiled
        self.threaded = threaded
        self.thread_count = torch.get_num_threads() if threaded else 1
        self.effective_worker_count = None
        self.lut = lut
        self.shared = shared
        self.preindexed = preindexed
        self.int32 = int32
        self.int32_fallback_count = 0
        self._preindex_function = preindex_function
        self._preindex_cache = {}
        self._preindex_lock = threading.RLock()
        self._function = _configure(
            function, tiled=tiled, lut=lut, shared=shared, int32=int32
        )
        self._worker_ids = worker_ids

    def worker_thread_ids(self):
        if self._worker_ids is None:
            return []
        count = self._worker_ids(None, 0)
        ids = (ctypes.c_uint64 * count)()
        self._worker_ids(ids, count)
        return [int(value) for value in ids if value]

    def _preindexed_weights(self, source, packed, width, out_features):
        key = id(source)
        version = source._version
        cached = self._preindex_cache.get(key)
        if cached is not None and cached[0] is source and cached[1] == version:
            return cached[2]
        with self._preindex_lock:
            cached = self._preindex_cache.get(key)
            if (
                cached is not None
                and cached[0] is source
                and cached[1] == source._version
            ):
                return cached[2]
            groups = (width + 2) // 3
            indices = torch.empty((out_features, groups), dtype=torch.uint8)
            status = self._preindex_function(
                ctypes.cast(packed.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(indices.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                width,
                out_features,
            )
            if status:
                raise ValueError(
                    "Packed BitLinear weights contain an invalid ternary symbol"
                )
            self._preindex_cache[key] = (source, source._version, indices)
            return indices

    def linear(
        self,
        inputs,
        packed,
        out_features,
        weight_scale,
        profile_timings=None,
        *,
        _quantized_activations=None,
    ):
        linear_started = perf_counter() if profile_timings is not None else None
        validation_started = linear_started
        if inputs.device.type != "cpu" or packed.device.type != "cpu":
            raise ValueError(f"{self.name} supports CPU tensors only")
        if (
            packed.dtype != torch.uint8
            or packed.ndim != 2
            or not packed.numel()
            or type(out_features) is not int
            or not 0 < out_features <= packed.shape[0] * 4
            or inputs.shape[-1] != packed.shape[1]
        ):
            raise ValueError("BitLinear input width mismatch")
        if validation_started is not None:
            profile_timings["python_input_validation_seconds"] = profile_timings.get(
                "python_input_validation_seconds", 0.0
            ) + (perf_counter() - validation_started)
        from .bitnet import quantize_activations_fixed

        if _quantized_activations is None:
            q, exponent = quantize_activations_fixed(
                inputs, profile_timings=profile_timings
            )
        else:
            q, exponent = _quantized_activations
            rows = inputs.numel() // inputs.shape[-1]
            if (
                not isinstance(q, torch.Tensor)
                or q.dtype != torch.int32
                or q.device.type != "cpu"
                or not q.is_contiguous()
                or tuple(q.shape) != (rows, inputs.shape[-1])
                or not isinstance(exponent, torch.Tensor)
                or exponent.dtype not in (torch.int32, torch.int64)
                or exponent.device.type != "cpu"
                or tuple(exponent.shape) != (rows,)
            ):
                raise ValueError("Shared BitLinear activations are incompatible")
        if profile_timings is not None:
            profile_timings["activation_input_bytes"] = (
                profile_timings.get("activation_input_bytes", 0)
                + inputs.numel() * inputs.element_size()
            )
            profile_timings["activation_quantized_bytes"] = (
                profile_timings.get("activation_quantized_bytes", 0)
                + q.numel() * q.element_size()
            )
        copy_started = perf_counter() if profile_timings is not None else None
        weights = packed.contiguous()
        if copy_started is not None:
            profile_timings["packed_weight_contiguous_seconds"] = profile_timings.get(
                "packed_weight_contiguous_seconds", 0.0
            ) + (perf_counter() - copy_started)
            profile_timings["packed_weight_contiguous_copy_bytes"] = (
                profile_timings.get("packed_weight_contiguous_copy_bytes", 0)
                + (packed.numel() if not packed.is_contiguous() else 0)
            )
        allocation_started = perf_counter() if profile_timings is not None else None
        rows = torch.empty((q.shape[0], out_features), dtype=torch.int64)
        if allocation_started is not None:
            profile_timings["output_allocation_seconds"] = profile_timings.get(
                "output_allocation_seconds", 0.0
            ) + (perf_counter() - allocation_started)
            profile_timings["output_allocation_bytes"] = (
                profile_timings.get("output_allocation_bytes", 0)
                + rows.numel() * rows.element_size()
            )
        if self.int32:
            validation_ns = ctypes.c_int64()
            eligibility_ns = ctypes.c_int64()
            scheduling_ns = ctypes.c_int64()
            effective_workers = ctypes.c_size_t()
            thread_count = self.thread_count if self.threaded else 1
            pointers = (
                ctypes.byref(validation_ns),
                ctypes.byref(eligibility_ns),
                ctypes.byref(scheduling_ns),
                ctypes.byref(effective_workers),
            )
            if profile_timings is None:
                pointers = (None, None, None, ctypes.byref(effective_workers))
            native_started = perf_counter() if profile_timings is not None else None
            status = self._function(
                ctypes.cast(q.data_ptr(), ctypes.POINTER(ctypes.c_int32)),
                ctypes.cast(weights.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(rows.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                q.shape[0],
                q.shape[1],
                out_features,
                thread_count,
                *pointers,
            )
            int32_native_wall = (
                perf_counter() - native_started if native_started is not None else 0.0
            )
            if profile_timings is not None:
                profile_timings["int32_eligibility_scan_seconds"] = (
                    profile_timings.get("int32_eligibility_scan_seconds", 0.0)
                    + eligibility_ns.value / 1e9
                )
                profile_timings["packed_validation_seconds"] = (
                    profile_timings.get("packed_validation_seconds", 0.0)
                    + validation_ns.value / 1e9
                )
                profile_timings["packed_weight_validation_bytes_scanned"] = (
                    profile_timings.get("packed_weight_validation_bytes_scanned", 0)
                    + weights.numel()
                )
                profile_timings["thread_scheduling_seconds"] = (
                    profile_timings.get("thread_scheduling_seconds", 0.0)
                    + scheduling_ns.value / 1e9
                )
                profile_timings["native_call_wall_seconds"] = (
                    profile_timings.get("native_call_wall_seconds", 0.0)
                    + int32_native_wall
                )
            if status == 2:
                # Keep the old exact AVX2/int64 kernel as the runtime fallback.
                # Revalidation in that ABI preserves mutation detection if the
                # packed tensor changed after the int32 check.
                self.int32_fallback_count += 1
                if profile_timings is not None:
                    profile_timings["int32_eligibility_fallbacks"] = (
                        profile_timings.get("int32_eligibility_fallbacks", 0) + 1
                    )
                _handle, fallback_function, _worker_ids = _tiled_avx2_backend()
                fallback_validation = ctypes.c_int64()
                fallback_scheduling = ctypes.c_int64()
                fallback_started = (
                    perf_counter() if profile_timings is not None else None
                )
                status = fallback_function(
                    ctypes.cast(q.data_ptr(), ctypes.POINTER(ctypes.c_int32)),
                    ctypes.cast(weights.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.cast(rows.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                    q.shape[0],
                    q.shape[1],
                    out_features,
                    thread_count,
                    ctypes.byref(fallback_validation)
                    if profile_timings is not None
                    else None,
                    ctypes.byref(fallback_scheduling)
                    if profile_timings is not None
                    else None,
                    ctypes.byref(effective_workers),
                )
                if profile_timings is not None:
                    profile_timings["native_call_wall_seconds"] += (
                        perf_counter() - fallback_started
                    )
                    profile_timings["packed_validation_seconds"] += (
                        fallback_validation.value / 1e9
                    )
                    profile_timings["packed_weight_validation_bytes_scanned"] = (
                        profile_timings.get("packed_weight_validation_bytes_scanned", 0)
                        + weights.numel()
                    )
                    profile_timings["thread_scheduling_seconds"] = (
                        profile_timings.get("thread_scheduling_seconds", 0.0)
                        + fallback_scheduling.value / 1e9
                    )
            if status:
                raise ValueError(
                    "Packed BitLinear weights contain an invalid ternary symbol"
                )
            self.effective_worker_count = effective_workers.value
            if profile_timings is not None:
                profile_timings["native_worker_count"] = max(
                    profile_timings.get("native_worker_count", 1),
                    effective_workers.value,
                )
            rescale_started = perf_counter() if profile_timings is not None else None
            values = torch.ldexp(rows.float(), (exponent - 14)[:, None]).to(
                inputs.dtype
            )
            values = values * weight_scale
            if rescale_started is not None:
                profile_timings["output_rescaling_seconds"] = profile_timings.get(
                    "output_rescaling_seconds", 0.0
                ) + (perf_counter() - rescale_started)
            if linear_started is not None:
                profile_timings["packed_backend_linear_wall_seconds"] = (
                    profile_timings.get("packed_backend_linear_wall_seconds", 0.0)
                    + (perf_counter() - linear_started)
                )
            return values.reshape(*inputs.shape[:-1], out_features)
        if self.shared:
            preindex_started = perf_counter() if profile_timings is not None else None
            indices = (
                self._preindexed_weights(packed, weights, q.shape[1], out_features)
                if self.preindexed
                else None
            )
            if preindex_started is not None and self.preindexed:
                profile_timings["packed_weight_preindex_seconds"] = profile_timings.get(
                    "packed_weight_preindex_seconds", 0.0
                ) + (perf_counter() - preindex_started)
            timers = [ctypes.c_int64() for _ in range(5)]
            workspace_bytes = ctypes.c_size_t()
            effective_workers = ctypes.c_size_t()
            pointers = [ctypes.byref(value) for value in timers]
            if profile_timings is None:
                pointers = [None] * len(timers)
            thread_count = self.thread_count if self.threaded else 1

            def run_once(index_tensor):
                return self._function(
                    ctypes.cast(q.data_ptr(), ctypes.POINTER(ctypes.c_int32)),
                    ctypes.cast(weights.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.cast(index_tensor.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
                    if index_tensor is not None
                    else None,
                    ctypes.cast(rows.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                    q.shape[0],
                    q.shape[1],
                    out_features,
                    thread_count,
                    *pointers,
                    ctypes.byref(workspace_bytes)
                    if profile_timings is not None
                    else None,
                    ctypes.byref(effective_workers),
                )

            status = run_once(indices)
            if status == 2 and self.preindexed:
                with self._preindex_lock:
                    self._preindex_cache.pop(id(packed), None)
                    indices = self._preindexed_weights(
                        packed, weights, q.shape[1], out_features
                    )
                status = run_once(indices)
            if profile_timings is not None:
                profile_timings["native_worker_count"] = max(
                    profile_timings.get("native_worker_count", 1),
                    effective_workers.value,
                )
                profile_timings["packed_validation_seconds"] += timers[0].value / 1e9
                profile_timings["shared_lut_construction_seconds"] = (
                    profile_timings.get("shared_lut_construction_seconds", 0.0)
                    + timers[1].value / 1e9
                )
                profile_timings["shared_lut_lookup_accumulation_worker_seconds"] = (
                    profile_timings.get(
                        "shared_lut_lookup_accumulation_worker_seconds", 0.0
                    )
                    + timers[2].value / 1e9
                )
                profile_timings["shared_lut_output_write_worker_seconds"] = (
                    profile_timings.get("shared_lut_output_write_worker_seconds", 0.0)
                    + timers[3].value / 1e9
                )
                profile_timings["thread_scheduling_seconds"] += timers[4].value / 1e9
                profile_timings["shared_lut_workspace_bytes_peak"] = max(
                    profile_timings.get("shared_lut_workspace_bytes_peak", 0),
                    workspace_bytes.value,
                )
                if self.preindexed:
                    profile_timings["packed_weight_preindexed_storage_bytes"] = sum(
                        entry[2].numel() for entry in self._preindex_cache.values()
                    )
                if profile_timings is not None:
                    index_bytes = indices.numel() if indices is not None else 0
                    validation_bytes = weights.numel() + (
                        out_features * q.shape[1] if indices is not None else 0
                    )
                    compute_bytes = (
                        0
                        if indices is not None
                        else out_features * q.shape[1] * q.shape[0]
                    )
                    derived_bytes = index_bytes * (q.shape[0] + 1)
                    profile_timings["packed_weight_logical_validation_bytes"] = (
                        validation_bytes
                    )
                    profile_timings["packed_weight_logical_compute_bytes"] = (
                        compute_bytes
                    )
                    profile_timings["derived_index_logical_bytes_read"] = derived_bytes
                    profile_timings["packed_weight_logical_bytes_read_estimate"] = (
                        validation_bytes + compute_bytes + derived_bytes
                    )
            self.effective_worker_count = effective_workers.value
            if status:
                raise ValueError(
                    "Packed BitLinear weights contain an invalid ternary symbol or stale derived indices"
                )
            rescale_started = perf_counter() if profile_timings is not None else None
            values = torch.ldexp(rows.float(), (exponent - 14)[:, None]).to(
                inputs.dtype
            )
            values = values * weight_scale
            if rescale_started is not None:
                profile_timings["output_rescaling_seconds"] = profile_timings.get(
                    "output_rescaling_seconds", 0.0
                ) + (perf_counter() - rescale_started)
            return values.reshape(*inputs.shape[:-1], out_features)
        abi_args_started = perf_counter() if profile_timings is not None else None
        args = (
            ctypes.cast(q.data_ptr(), ctypes.POINTER(ctypes.c_int32)),
            ctypes.cast(weights.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
            ctypes.cast(rows.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            q.shape[0],
            q.shape[1],
            out_features,
        )
        if abi_args_started is not None:
            profile_timings["native_abi_argument_preparation_seconds"] = (
                profile_timings.get("native_abi_argument_preparation_seconds", 0.0)
                + (perf_counter() - abi_args_started)
            )
        if self.lut:
            timings = [ctypes.c_int64() for _ in range(5)]
            workspace_bytes = ctypes.c_size_t()
            effective_workers = ctypes.c_size_t()
            call_timings = [ctypes.byref(value) for value in timings]
            if profile_timings is None:
                call_timings = [None] * len(timings)
            thread_count = self.thread_count if self.threaded else 1
            status = self._function(
                *args,
                thread_count,
                call_timings[0],
                call_timings[1],
                call_timings[2],
                call_timings[3],
                call_timings[4],
                ctypes.byref(workspace_bytes) if profile_timings is not None else None,
                ctypes.byref(effective_workers),
            )
            self.effective_worker_count = effective_workers.value
            if profile_timings is not None:
                profile_timings["native_worker_count"] = max(
                    profile_timings.get("native_worker_count", 1),
                    effective_workers.value,
                )
                profile_timings["packed_validation_seconds"] += timings[0].value / 1e9
                profile_timings["lut_construction_seconds"] += timings[1].value / 1e9
                profile_timings["packed_weight_index_decoding_seconds"] += (
                    timings[2].value / 1e9
                )
                profile_timings["lut_lookup_accumulation_seconds"] += (
                    timings[3].value / 1e9
                )
                profile_timings["thread_scheduling_seconds"] += timings[4].value / 1e9
                profile_timings["lut_workspace_bytes_peak"] = max(
                    profile_timings.get("lut_workspace_bytes_peak", 0),
                    workspace_bytes.value,
                )
                profile_timings["lut_table_entries"] = 27
                profile_timings["lut_group_size"] = 3
                profile_timings["lut_output_tile_rows"] = 16
        elif self.tiled:
            validation_ns = ctypes.c_int64()
            scheduling_ns = ctypes.c_int64()
            thread_count = self.thread_count
            effective_workers = ctypes.c_size_t()
            abi_started = perf_counter() if profile_timings is not None else None
            validation_pointer = (
                ctypes.byref(validation_ns) if profile_timings is not None else None
            )
            scheduling_pointer = (
                ctypes.byref(scheduling_ns) if profile_timings is not None else None
            )
            worker_pointer = ctypes.byref(effective_workers)
            if abi_started is not None:
                profile_timings["native_abi_argument_preparation_seconds"] += (
                    perf_counter() - abi_started
                )
            native_started = perf_counter() if profile_timings is not None else None
            status = self._function(
                *args,
                thread_count,
                validation_pointer,
                scheduling_pointer,
                worker_pointer,
            )
            if profile_timings is not None:
                native_wall = perf_counter() - native_started
                profile_timings["native_call_wall_seconds"] = (
                    profile_timings.get("native_call_wall_seconds", 0.0) + native_wall
                )
                profile_timings["native_worker_count"] = max(
                    profile_timings.get("native_worker_count", 1),
                    effective_workers.value,
                )
                profile_timings["packed_validation_seconds"] += (
                    validation_ns.value / 1e9
                )
                profile_timings["packed_weight_validation_bytes_scanned"] = (
                    profile_timings.get("packed_weight_validation_bytes_scanned", 0)
                    + weights.numel()
                )
                profile_timings["thread_scheduling_seconds"] += (
                    scheduling_ns.value / 1e9
                )
            self.effective_worker_count = effective_workers.value
        else:
            status = self._function(*args)
            self.effective_worker_count = 1
        if status:
            raise ValueError(
                "Packed BitLinear weights contain an invalid ternary symbol"
            )
        rescale_started = perf_counter() if profile_timings is not None else None
        values = torch.ldexp(rows.float(), (exponent - 14)[:, None]).to(inputs.dtype)
        values = values * weight_scale
        if rescale_started is not None:
            profile_timings["output_rescaling_seconds"] = profile_timings.get(
                "output_rescaling_seconds", 0.0
            ) + (perf_counter() - rescale_started)
        if linear_started is not None:
            profile_timings["packed_backend_linear_wall_seconds"] = profile_timings.get(
                "packed_backend_linear_wall_seconds", 0.0
            ) + (perf_counter() - linear_started)
        return values.reshape(*inputs.shape[:-1], out_features)


@lru_cache(maxsize=1)
def _scalar_backend():
    library = _load_library(_library(SCALAR_SOURCE, "scalar"))
    return library, PackedCPUBackend(
        "packed-scalar", library.bnnms_bitnet_packed_linear_scalar
    )


@lru_cache(maxsize=1)
def _avx2_backend():
    scalar_library, _ = _scalar_backend()
    _check_avx2(scalar_library.bnnms_bitnet_has_avx2())
    library = _load_library(_library(AVX2_SOURCE, "avx2"))
    return PackedCPUBackend("packed-avx2", library.bnnms_bitnet_packed_linear_avx2)


@lru_cache(maxsize=1)
def _tiled_avx2_backend():
    scalar_library, _ = _scalar_backend()
    _check_avx2(scalar_library.bnnms_bitnet_has_avx2())
    library = _load_library(_library(TILED_SOURCE, "avx2_tiled"))
    function = library.bnnms_bitnet_packed_linear_avx2_tiled
    worker_ids = library.bnnms_bitnet_worker_thread_ids
    worker_ids.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    worker_ids.restype = ctypes.c_size_t
    return library, function, worker_ids


@lru_cache(maxsize=4)
def _int32_avx2_backend(threaded, activation_reuse=False):
    scalar_library, _ = _scalar_backend()
    _check_avx2(scalar_library.bnnms_bitnet_has_avx2())
    library = _load_library(_library(INT32_AVX2_SOURCE, "avx2_int32"))
    function_name = (
        "bnnms_bitnet_packed_linear_avx2_int32_reuse"
        if activation_reuse
        else "bnnms_bitnet_packed_linear_avx2_int32"
    )
    function = getattr(library, function_name)
    worker_ids = library.bnnms_bitnet_int32_worker_thread_ids
    worker_ids.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    worker_ids.restype = ctypes.c_size_t
    if activation_reuse:
        name = (
            "packed-avx2-int32-reuse-threaded"
            if threaded
            else "packed-avx2-int32-reuse"
        )
    else:
        name = "packed-avx2-int32-threaded" if threaded else "packed-avx2-int32"
    return PackedCPUBackend(
        name, function, threaded=threaded, worker_ids=worker_ids, int32=True
    )


@lru_cache(maxsize=1)
def _avx512_vnni_library():
    scalar_library, _ = _scalar_backend()
    _check_avx512_vnni(scalar_library.bnnms_bitnet_has_avx512_vnni())
    library = _load_library(_library(AVX512_SOURCE, "avx512_vnni"))
    worker_ids = library.bnnms_bitnet_worker_thread_ids
    worker_ids.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    worker_ids.restype = ctypes.c_size_t
    return library, library.bnnms_bitnet_packed_linear_avx512_vnni, worker_ids


@lru_cache(maxsize=1)
def _lut_library():
    library = _load_library(_library(LUT_SOURCE, "lut"))
    worker_ids = library.bnnms_bitnet_worker_thread_ids
    worker_ids.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    worker_ids.restype = ctypes.c_size_t
    return library, library.bnnms_bitnet_packed_linear_lut, worker_ids


@lru_cache(maxsize=1)
def _lut_shared_library():
    library = _load_library(_library(LUT_SHARED_SOURCE, "lut_shared"))
    worker_ids = library.bnnms_bitnet_worker_thread_ids
    worker_ids.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    worker_ids.restype = ctypes.c_size_t
    function = library.bnnms_bitnet_packed_linear_lut_shared
    preindex = library.bnnms_bitnet_preindex_weights
    preindex.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    preindex.restype = ctypes.c_int
    return library, function, preindex, worker_ids


def _check_avx2(supported):
    if not supported:
        raise RuntimeError(
            "packed-avx2 requires an x86 CPU and operating system with AVX2 enabled"
        )


def _check_avx512_vnni(supported):
    if not supported:
        raise RuntimeError(
            "packed-avx512 requires x86 AVX-512F and AVX-512 VNNI support enabled by the operating system"
        )


def resolve_backend(name):
    if name == "reference":
        return None
    if name == "packed-scalar":
        return _scalar_backend()[1]
    if name == "packed-avx2":
        return _avx2_backend()
    if name == "packed-avx2-tiled":
        _library_handle, function, _worker_ids = _tiled_avx2_backend()
        return PackedCPUBackend(name, function, tiled=True)
    if name == "packed-avx2-threaded":
        _library_handle, function, worker_ids = _tiled_avx2_backend()
        return PackedCPUBackend(
            name, function, tiled=True, threaded=True, worker_ids=worker_ids
        )
    if name in {"packed-avx2-int32", "packed-avx2-int32-threaded"}:
        return _int32_avx2_backend(name.endswith("-threaded"))
    if name in {
        "packed-avx2-int32-reuse",
        "packed-avx2-int32-reuse-threaded",
    }:
        return _int32_avx2_backend(name.endswith("-threaded"), activation_reuse=True)
    if name in {"packed-avx512", "packed-avx512-threaded"}:
        _library_handle, function, worker_ids = _avx512_vnni_library()
        return PackedCPUBackend(
            name,
            function,
            tiled=True,
            threaded=name.endswith("-threaded"),
            worker_ids=worker_ids,
        )
    if name in {"packed-lut-scalar", "packed-lut-threaded"}:
        _library_handle, function, worker_ids = _lut_library()
        return PackedCPUBackend(
            name,
            function,
            threaded=name.endswith("-threaded"),
            worker_ids=worker_ids,
            lut=True,
        )
    if name in {
        "packed-lut-shared",
        "packed-lut-shared-threaded",
        "packed-lut-preindexed",
        "packed-lut-preindexed-threaded",
    }:
        _library_handle, function, preindex, worker_ids = _lut_shared_library()
        return PackedCPUBackend(
            name,
            function,
            threaded=name.endswith("-threaded"),
            worker_ids=worker_ids,
            shared=True,
            preindexed="preindexed" in name,
            preindex_function=preindex,
        )
    if name == "auto":
        for backend in (_try_avx2, _try_scalar):
            selected = backend()
            if selected is not None:
                return selected
        return None
    raise ValueError(f"Unsupported BitNet backend: {name}")


def backend_runtime_metadata(name, backend=None):
    """Describe requirements and observed dispatch state without reading timers."""
    name = name or "reference"
    requirements = {
        "packed-avx2": ["x86", "AVX2", "OS-enabled AVX state"],
        "packed-avx2-tiled": ["x86", "AVX2", "OS-enabled AVX state"],
        "packed-avx2-threaded": ["x86", "AVX2", "OS-enabled AVX state"],
        "packed-avx2-int32": ["x86", "AVX2", "OS-enabled AVX state"],
        "packed-avx2-int32-threaded": [
            "x86",
            "AVX2",
            "OS-enabled AVX state",
        ],
        "packed-avx2-int32-reuse": ["x86", "AVX2", "OS-enabled AVX state"],
        "packed-avx2-int32-reuse-threaded": [
            "x86",
            "AVX2",
            "OS-enabled AVX state",
        ],
        "packed-avx512": ["x86", "AVX-512F", "AVX-512 VNNI", "OS-enabled ZMM state"],
        "packed-avx512-threaded": [
            "x86",
            "AVX-512F",
            "AVX-512 VNNI",
            "OS-enabled ZMM state",
        ],
    }.get(name, [])
    return {
        "backend_requested_or_selected": name,
        "runtime_isa_requirements": requirements,
        "native_extension_build_requirement": (
            "C++ compiler only when this backend has no compatible cached library"
            if name.startswith("packed-")
            else None
        ),
        "threaded": bool(backend and backend.threaded),
        "native_worker_count_configured": (
            backend.thread_count
            if backend and backend.threaded
            else 1
            if backend
            else None
        ),
        "effective_worker_count_last_dispatch": (
            backend.effective_worker_count if backend else None
        ),
        "effective_worker_count_status": (
            "observed_after_dispatch"
            if backend and backend.effective_worker_count is not None
            else "unavailable_before_dispatch_or_reference_backend"
        ),
        "int32_fallback_count": backend.int32_fallback_count if backend else 0,
    }


def _try_avx2():
    try:
        return _avx2_backend()
    except RuntimeError:
        return None


def _try_scalar():
    try:
        return _scalar_backend()[1]
    except RuntimeError:
        return None
