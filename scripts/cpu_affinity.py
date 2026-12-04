"""Small standard-library CPU topology and affinity helpers for the CLI."""

import ctypes
import os
import re
import sys
from pathlib import Path


class _GroupAffinity(ctypes.Structure):
    _fields_ = [
        ("mask", ctypes.c_size_t),
        ("group", ctypes.c_ushort),
        ("reserved", ctypes.c_ushort * 3),
    ]


def _windows_kernel():
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetCurrentThread.restype = ctypes.c_void_p
    kernel.GetLogicalProcessorInformationEx.argtypes = [
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ulong),
    ]
    kernel.GetLogicalProcessorInformationEx.restype = ctypes.c_int
    kernel.GetThreadGroupAffinity.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_GroupAffinity),
    ]
    kernel.GetThreadGroupAffinity.restype = ctypes.c_int
    kernel.GetProcessAffinityMask.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel.GetProcessAffinityMask.restype = ctypes.c_int
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel.SetProcessAffinityMask.restype = ctypes.c_int
    kernel.OpenThread.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenThread.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    return kernel


def parse_cpu_list(expression):
    selected = set()
    for part in expression.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part.strip())
        if not match:
            raise ValueError(f"Invalid CPU affinity item: {part!r}")
        first, last = int(match[1]), int(match[2] or match[1])
        if last < first:
            raise ValueError(f"Invalid descending CPU range: {part!r}")
        selected.update(range(first, last + 1))
    if not selected:
        raise ValueError("CPU affinity list cannot be empty")
    return sorted(selected)


def _linux_topology():
    allowed = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else list(range(os.cpu_count() or 1))
    )
    cores = {}
    for cpu in allowed:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            package = (root / "physical_package_id").read_text().strip()
            core = (root / "core_id").read_text().strip()
            siblings = (root / "thread_siblings_list").read_text().strip()
            cores[cpu] = {
                "package": package,
                "core": core,
                "siblings": parse_cpu_list(siblings),
            }
        except (OSError, ValueError):
            cores[cpu] = {"package": None, "core": None, "siblings": [cpu]}
    return {
        "available_cpus": allowed,
        "cpus": cores,
        "restriction_source": "process affinity"
        if hasattr(os, "sched_getaffinity")
        else "os.cpu_count",
    }


def cpu_topology():
    if sys.platform.startswith("linux"):
        return _linux_topology()
    if os.name == "nt":
        kernel = _windows_kernel()

        required = ctypes.c_ulong()
        kernel.GetLogicalProcessorInformationEx(0xFFFF, None, ctypes.byref(required))
        buffer = ctypes.create_string_buffer(required.value)
        cores, packages = {}, {}
        if required.value and kernel.GetLogicalProcessorInformationEx(
            0xFFFF, buffer, ctypes.byref(required)
        ):
            offset = core_index = package_index = 0
            while offset < required.value:
                relation = ctypes.c_ulong.from_buffer(buffer, offset).value
                size = ctypes.c_ulong.from_buffer(buffer, offset + 4).value
                if relation in (0, 3):
                    count = ctypes.c_ushort.from_buffer(buffer, offset + 30).value
                    siblings = []
                    for i in range(count):
                        group = _GroupAffinity.from_buffer(
                            buffer, offset + 32 + i * ctypes.sizeof(_GroupAffinity)
                        )
                        siblings.extend(
                            group.group * 64 + bit
                            for bit in range(64)
                            if group.mask & (1 << bit)
                        )
                    if relation == 0:
                        for cpu in siblings:
                            cores[cpu] = {
                                "package": None,
                                "core": core_index,
                                "siblings": siblings,
                            }
                        core_index += 1
                    else:
                        packages.update((cpu, package_index) for cpu in siblings)
                        package_index += 1
                if not size:
                    break
                offset += size
        for cpu, info in cores.items():
            info["package"] = packages.get(cpu)
        current = _GroupAffinity()
        process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
        if kernel.GetThreadGroupAffinity(
            kernel.GetCurrentThread(), ctypes.byref(current)
        ) and kernel.GetProcessAffinityMask(
            kernel.GetCurrentProcess(),
            ctypes.byref(process_mask),
            ctypes.byref(system_mask),
        ):
            ids = [
                current.group * 64 + bit
                for bit in range(64)
                if process_mask.value & current.mask & (1 << bit)
            ]
        else:
            ids = sorted(cores) or list(range(os.cpu_count() or 1))
        return {
            "available_cpus": ids,
            "cpus": {
                i: cores.get(i, {"package": None, "core": None, "siblings": [i]})
                for i in ids
            },
            "restriction_source": "process affinity mask and processor group",
        }
    ids = list(range(os.cpu_count() or 1))
    return {
        "available_cpus": ids,
        "cpus": {i: {"package": None, "core": None, "siblings": [i]} for i in ids},
        "restriction_source": "os.cpu_count",
    }


def apply_cpu_affinity(expression):
    if expression is None:
        return cpu_topology()["available_cpus"]
    requested = parse_cpu_list(expression)
    topology = cpu_topology()
    unavailable = sorted(set(requested) - set(topology["available_cpus"]))
    if unavailable:
        raise ValueError(f"CPU IDs unavailable to this process: {unavailable}")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, requested)
    elif os.name == "nt":
        kernel = _windows_kernel()
        if len({cpu // 64 for cpu in requested}) != 1:
            raise ValueError("Windows process affinity cannot span processor groups")
        group = requested[0] // 64
        current_group = _GroupAffinity()
        if (
            not kernel.GetThreadGroupAffinity(
                kernel.GetCurrentThread(), ctypes.byref(current_group)
            )
            or current_group.group != group
        ):
            raise ValueError("Requested CPUs are outside the process processor group")
        mask = sum(1 << (cpu % 64) for cpu in requested)
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask):
            raise OSError("Windows could not apply the requested process affinity")
    else:
        raise RuntimeError("Explicit CPU affinity is unsupported on this platform")
    return cpu_topology()["available_cpus"]


def native_worker_affinities(thread_ids):
    result = {}
    for thread_id in thread_ids:
        try:
            if sys.platform.startswith("linux"):
                path = Path(f"/proc/self/task/{thread_id}/status")
                allowed = next(
                    line.split(":", 1)[1].strip()
                    for line in path.read_text().splitlines()
                    if line.startswith("Cpus_allowed_list:")
                )
                result[str(thread_id)] = parse_cpu_list(allowed)
            elif os.name == "nt":
                kernel = _windows_kernel()
                handle = kernel.OpenThread(0x0040, False, int(thread_id))
                affinity = _GroupAffinity()
                if handle and kernel.GetThreadGroupAffinity(
                    handle, ctypes.byref(affinity)
                ):
                    result[str(thread_id)] = [
                        affinity.group * 64 + bit
                        for bit in range(64)
                        if affinity.mask & (1 << bit)
                    ]
                    kernel.CloseHandle(handle)
                else:
                    result[str(thread_id)] = None
        except (OSError, StopIteration, ValueError):
            result[str(thread_id)] = None
    return result
