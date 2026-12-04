"""Portable hardware discovery and safe, versioned execution profile storage."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

SCHEMA_VERSION = 1
PROFILE_METHOD_VERSION = 1
MAX_PROFILE_BYTES = 4 * 1024 * 1024
PROFILE_FILES = {
    "hardware": "hardware.json",
    "kernels": "kernel-profile.json",
    "plans": "execution-plans.json",
}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fingerprint(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def default_profile_dir():
    if os.environ.get("BNNMS_HARDWARE_PROFILE_DIR"):
        return Path(os.environ["BNNMS_HARDWARE_PROFILE_DIR"]).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "bananamilkshakes" / "hardware-profiles"


def _linux_cpu():
    cpuinfo = {}
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                cpuinfo.setdefault(key.strip().lower(), value.strip())
    except OSError:
        pass
    allowed = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else list(range(os.cpu_count() or 1))
    )
    online_path = Path("/sys/devices/system/cpu/online")
    try:
        online = _parse_linux_cpu_list(online_path.read_text().strip())
    except (OSError, ValueError):
        online = list(range(os.cpu_count() or 1))
    processors = {}
    for cpu in online:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            package = (root / "physical_package_id").read_text().strip()
            core = (root / "core_id").read_text().strip()
            siblings = _parse_linux_cpu_list(
                (root / "thread_siblings_list").read_text().strip()
            )
        except (OSError, ValueError):
            package, core, siblings = None, None, [cpu]
        processors[str(cpu)] = {
            "package": package,
            "core": core,
            "siblings": siblings,
        }
    caches = {}
    for cpu in online:
        for cache in Path(f"/sys/devices/system/cpu/cpu{cpu}/cache").glob("index*"):
            try:
                record = {
                    "level": int((cache / "level").read_text()),
                    "type": (cache / "type").read_text().strip().lower(),
                    "size_bytes": _parse_size((cache / "size").read_text().strip()),
                    "line_bytes": int((cache / "coherency_line_size").read_text()),
                    "associativity": int((cache / "ways_of_associativity").read_text()),
                    "shared_cpus": _parse_linux_cpu_list(
                        (cache / "shared_cpu_list").read_text().strip()
                    ),
                    "instance_id": (cache / "id").read_text().strip(),
                }
                key = (
                    record["level"],
                    record["type"],
                    record["instance_id"],
                    tuple(record["shared_cpus"]),
                )
                caches[key] = record
            except (OSError, ValueError):
                continue
    flags = set(cpuinfo.get("flags", cpuinfo.get("features", "")).lower().split())
    isa = sorted(
        flags.intersection(
            {
                "sse4_2",
                "avx",
                "avx2",
                "avx512f",
                "avx512bw",
                "avx512vl",
                "avx512_vnni",
                "amx_tile",
                "neon",
                "asimd",
                "sve",
            }
        )
    )
    physical = sorted(
        {
            (v["package"], v["core"])
            for v in processors.values()
            if v["package"] is not None and v["core"] is not None
        }
    )
    available_physical = {
        (processors[str(cpu)]["package"], processors[str(cpu)]["core"])
        for cpu in allowed
        if str(cpu) in processors
        and processors[str(cpu)]["package"] is not None
        and processors[str(cpu)]["core"] is not None
    }
    numa = []
    for node in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
        try:
            cpus = _parse_linux_cpu_list((node / "cpulist").read_text().strip())
            memory = re.search(r"MemTotal:\s+(\d+) kB", (node / "meminfo").read_text())
            numa.append(
                {
                    "node": node.name,
                    "cpus": cpus,
                    "memory_bytes": int(memory[1]) * 1024 if memory else None,
                }
            )
        except (OSError, ValueError):
            continue
    return {
        "vendor": cpuinfo.get("vendor_id"),
        "model_name": cpuinfo.get("model name"),
        "family": _integer_or_none(cpuinfo.get("cpu family")),
        "model": _integer_or_none(cpuinfo.get("model")),
        "stepping": _integer_or_none(cpuinfo.get("stepping")),
        "architecture": platform.machine() or None,
        "physical_cores": len(physical) if physical else None,
        "physical_cores_available": len(available_physical)
        if available_physical
        else None,
        "logical_processors": online,
        "logical_processors_available": allowed,
        "processors": processors,
        "topology_complete": True,
        "smt_siblings": {cpu: item["siblings"] for cpu, item in processors.items()},
        "caches": sorted(
            caches.values(),
            key=lambda row: (row["level"], row["type"], row["instance_id"]),
        ),
        "numa_nodes": numa or None,
        "runtime_isa": isa,
        "vector_state": {
            "avx_os_state": "supported"
            if {"avx", "xsave"}.issubset(flags)
            else "unknown_or_unavailable",
            "avx512_os_state": "supported"
            if {"avx512f", "xsave"}.issubset(flags)
            else "unknown_or_unavailable",
        },
        "restriction_source": "sched_getaffinity"
        if hasattr(os, "sched_getaffinity")
        else "unknown",
    }


def _windows_cpu():
    try:
        from scripts.cpu_affinity import cpu_topology

        topology = cpu_topology()
    except (ImportError, OSError, AttributeError):
        topology = {
            "available_cpus": list(range(os.cpu_count() or 1)),
            "cpus": {},
            "restriction_source": "os.cpu_count",
        }
    processors = {
        str(cpu): {
            "package": info.get("package"),
            "core": info.get("core"),
            "siblings": info.get("siblings"),
        }
        for cpu, info in topology.get("cpus", {}).items()
    }
    physical = {
        (item["package"], item["core"])
        for item in processors.values()
        if item["package"] is not None and item["core"] is not None
    }
    caches = _windows_cache_topology()
    return {
        "vendor": None,
        "model_name": platform.processor() or None,
        "family": None,
        "model": None,
        "stepping": None,
        "architecture": platform.machine() or None,
        "physical_cores": len(physical) if physical else None,
        "physical_cores_available": len(physical) if physical else None,
        "logical_processors": topology.get("available_cpus"),
        "logical_processors_available": topology.get("available_cpus"),
        "processors": processors,
        "topology_complete": False,
        "smt_siblings": {cpu: info["siblings"] for cpu, info in processors.items()},
        "caches": caches,
        "numa_nodes": None,
        "runtime_isa": None,
        "vector_state": None,
        "restriction_source": topology.get("restriction_source", "unknown"),
    }


def _windows_cache_topology():
    try:
        kernel = ctypes.windll.kernel32
        kernel.GetLogicalProcessorInformationEx.argtypes = [
            ctypes.c_ulong,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ulong),
        ]
        kernel.GetLogicalProcessorInformationEx.restype = ctypes.c_int
        required = ctypes.c_ulong()
        kernel.GetLogicalProcessorInformationEx(2, None, ctypes.byref(required))
        if not required.value:
            return None
        buffer = ctypes.create_string_buffer(required.value)
        if not kernel.GetLogicalProcessorInformationEx(
            2, buffer, ctypes.byref(required)
        ):
            return None
        group_affinity_size = ctypes.sizeof(ctypes.c_size_t) + 8
        cache_types = {0: "unified", 1: "instruction", 2: "data", 3: "trace"}
        records = {}
        offset = 0
        while offset + 22 <= required.value:
            size = ctypes.c_ulong.from_buffer(buffer, offset + 4).value
            if not size or offset + size > required.value:
                break
            level = ctypes.c_ubyte.from_buffer(buffer, offset + 8).value
            associativity = ctypes.c_ubyte.from_buffer(buffer, offset + 9).value
            line_bytes = ctypes.c_ushort.from_buffer(buffer, offset + 10).value
            size_bytes = ctypes.c_ulong.from_buffer(buffer, offset + 12).value
            cache_type = ctypes.c_ulong.from_buffer(buffer, offset + 16).value
            # CACHE_RELATIONSHIP reserves 18 bytes after Type before GroupCount.
            groups = ctypes.c_ushort.from_buffer(buffer, offset + 38).value
            shared = []
            masks_start = offset + 40
            for index in range(groups):
                position = masks_start + index * group_affinity_size
                if position + group_affinity_size > offset + size:
                    break
                mask = ctypes.c_size_t.from_buffer(buffer, position).value
                group = ctypes.c_ushort.from_buffer(
                    buffer, position + ctypes.sizeof(ctypes.c_size_t)
                ).value
                shared.extend(
                    group * (ctypes.sizeof(ctypes.c_size_t) * 8) + bit
                    for bit in range(ctypes.sizeof(ctypes.c_size_t) * 8)
                    if mask & (1 << bit)
                )
            kind = cache_types.get(cache_type)
            if kind:
                record = {
                    "level": level,
                    "type": kind,
                    "size_bytes": size_bytes,
                    "line_bytes": line_bytes,
                    "associativity": None if associativity == 0xFF else associativity,
                    "fully_associative": associativity == 0xFF,
                    "shared_cpus": sorted(shared),
                    "instance_id": f"L{level}-{kind}-"
                    + ",".join(map(str, sorted(shared))),
                }
                records[(level, kind, tuple(record["shared_cpus"]))] = record
            offset += size
        return (
            sorted(
                records.values(),
                key=lambda item: (item["level"], item["type"], item["instance_id"]),
            )
            or None
        )
    except (AttributeError, OSError, ValueError):
        return None


def discover_hardware(*, accelerator_probe=None):
    """Discover stable capabilities; accelerator runtimes are probed only on request."""
    cpu = (
        _linux_cpu()
        if sys.platform.startswith("linux")
        else _windows_cpu()
        if os.name == "nt"
        else {
            "vendor": None,
            "model_name": platform.processor() or None,
            "family": None,
            "model": None,
            "stepping": None,
            "architecture": platform.machine() or None,
            "physical_cores": None,
            "physical_cores_available": None,
            "logical_processors": list(range(os.cpu_count() or 1)),
            "logical_processors_available": list(range(os.cpu_count() or 1)),
            "processors": None,
            "topology_complete": False,
            "smt_siblings": None,
            "caches": None,
            "numa_nodes": None,
            "runtime_isa": None,
            "vector_state": None,
            "restriction_source": "os.cpu_count",
        }
    )
    memory = _memory_limits()
    accelerators = (
        accelerator_probe() if accelerator_probe else {"status": "not_probed"}
    )
    hardware_identity = {
        "cpu": {
            key: cpu.get(key)
            for key in (
                "vendor",
                "model_name",
                "family",
                "model",
                "stepping",
                "architecture",
            )
        },
        "topology": {
            "physical_cores": cpu.get("physical_cores")
            if cpu.get("topology_complete")
            else None,
            "logical_processors": cpu.get("logical_processors")
            if cpu.get("topology_complete")
            else None,
            "processors": cpu.get("processors")
            if cpu.get("topology_complete")
            else None,
            "caches": cpu.get("caches") if cpu.get("topology_complete") else None,
        },
        "physical_memory_bytes": memory.get("physical_bytes"),
    }
    accelerator_identity = (
        [
            {
                key: device.get(key)
                for key in ("vendor", "name", "architecture", "memory_bytes")
            }
            for device in accelerators.get("devices", [])
        ]
        if accelerators.get("status") == "probed"
        else []
    )
    cpu_environment = {
        "allowed_processors": cpu.get("logical_processors_available"),
        "runtime_isa": cpu.get("runtime_isa"),
        "vector_state": cpu.get("vector_state"),
        "memory_limits": memory.get("limits"),
    }
    cpu_environment_fingerprint = _fingerprint(cpu_environment)
    accelerator_environment_fingerprint = _fingerprint(accelerators)
    environment = {
        "cpu_environment_fingerprint": cpu_environment_fingerprint,
        "accelerator_environment_fingerprint": accelerator_environment_fingerprint,
    }
    return {
        "cpu": cpu,
        "memory": memory,
        "accelerators": accelerators,
        "hardware_fingerprint": _fingerprint(hardware_identity),
        "accelerator_fingerprint": _fingerprint(accelerator_identity),
        "environment_fingerprint": _fingerprint(environment),
        "cpu_environment_fingerprint": cpu_environment_fingerprint,
        "accelerator_environment_fingerprint": accelerator_environment_fingerprint,
        "fingerprint_inputs": {
            "hardware": hardware_identity,
            "environment": environment,
        },
        "provenance": {
            "discovery_version": 1,
            "platform": sys.platform,
            "python_architecture": platform.machine(),
        },
    }


def _parse_linux_cpu_list(value):
    result = []
    for part in value.split(","):
        first, separator, last = part.partition("-")
        result.extend(range(int(first), int(last) + 1) if separator else [int(first)])
    return result


def _parse_size(value):
    match = re.fullmatch(r"(\d+)\s*([KMG]?)", value, re.IGNORECASE)
    if not match:
        raise ValueError(value)
    return (
        int(match[1]) * {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3}[match[2].upper()]
    )


def _integer_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _memory_limits():
    physical = None
    try:
        match = re.search(r"MemTotal:\s+(\d+) kB", Path("/proc/meminfo").read_text())
        physical = int(match[1]) * 1024 if match else None
    except OSError:
        if os.name == "nt":

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                physical = int(status.ullTotalPhys)
    limits = {}
    for path, name in (
        (Path("/sys/fs/cgroup/memory.max"), "cgroup_v2"),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), "cgroup_v1"),
    ):
        try:
            value = path.read_text().strip()
            if value != "max":
                amount = int(value)
                if amount < 2**60:
                    limits[name] = amount
        except (OSError, ValueError):
            continue
    return {"physical_bytes": physical, "limits": limits or None}


def software_compatibility(*, implementation_files=()):
    versions = {}
    for name in ("torch", "safetensors", "transformers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    digest = hashlib.sha256()
    for path in sorted(map(Path, implementation_files), key=str):
        try:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        except OSError:
            continue
    compiler = (
        shutil.which("cl" if os.name == "nt" else "c++")
        or shutil.which("g++")
        or shutil.which("clang++")
    )
    compiler_version = None
    if compiler:
        try:
            import subprocess

            result = subprocess.run(
                [compiler, "/Bv"] if os.name == "nt" else [compiler, "--version"],
                capture_output=True,
                text=True,
                timeout=1,
                check=False,
            )
            compiler_version = (result.stdout or result.stderr)[:2048]
        except (OSError, subprocess.TimeoutExpired):
            compiler_version = "unavailable"
    value = {
        "python_version": platform.python_version(),
        "python_compiler": platform.python_compiler(),
        "platform": sys.platform,
        "machine": platform.machine(),
        "packages": versions,
        "native_compiler_path": compiler,
        "native_compiler_version": compiler_version,
        "implementation_sha256": digest.hexdigest(),
        "kernel_abi_version": 1,
        "profile_method_version": PROFILE_METHOD_VERSION,
    }
    return value | {"fingerprint": _fingerprint(value)}


@contextlib.contextmanager
def _exclusive_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            if stream.read(1) == b"":
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _atomic_write(path, value):
    payload = (_canonical(value) + "\n").encode()
    if len(payload) > MAX_PROFILE_BYTES:
        raise ValueError("Profile exceeds the maximum supported size")
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)


class ProfileStore:
    """Bounded JSON-only storage with atomic replacement and per-file locking."""

    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else default_profile_dir()

    def read(self, kind):
        path = self.directory / PROFILE_FILES[kind]
        try:
            raw = path.read_bytes()
            if len(raw) > MAX_PROFILE_BYTES:
                return None, "oversized"
            value = json.loads(raw.decode("utf-8"))
        except FileNotFoundError:
            return None, "missing"
        except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
            return None, "corrupt"
        if (
            not isinstance(value, dict)
            or value.get("schema_version") != SCHEMA_VERSION
            or value.get("record_type") != kind
            or not self._valid_payload(kind, value)
        ):
            status = (
                "unsupported_schema"
                if isinstance(value, dict)
                and value.get("schema_version") != SCHEMA_VERSION
                else "corrupt"
            )
            return None, status
        return value, "valid"

    @staticmethod
    def _valid_payload(kind, value):
        if kind == "hardware":
            return all(
                key not in value or isinstance(value[key], dict)
                for key in ("cpu", "memory", "accelerators", "provenance")
            )
        key = "records" if kind == "kernels" else "plans"
        entries = value.get(key, {})
        if not isinstance(entries, dict) or len(entries) > 4096:
            return False
        return all(
            isinstance(name, str)
            and len(name) <= 256
            and isinstance(entry, dict)
            and isinstance(entry.get("dependencies", {}), dict)
            and ("status" not in entry or isinstance(entry["status"], str))
            for name, entry in entries.items()
        )

    def write(self, kind, value):
        if kind not in PROFILE_FILES:
            raise ValueError(f"Unknown profile record type: {kind}")
        path = self.directory / PROFILE_FILES[kind]
        envelope = {**value, "schema_version": SCHEMA_VERSION, "record_type": kind}
        with _exclusive_lock(self.directory / f".{path.name}.lock"):
            _atomic_write(path, envelope)

    def update(self, kind, transform):
        if kind not in PROFILE_FILES:
            raise ValueError(f"Unknown profile record type: {kind}")
        path = self.directory / PROFILE_FILES[kind]
        with _exclusive_lock(self.directory / f".{path.name}.lock"):
            try:
                raw = path.read_bytes()
                old = (
                    json.loads(raw.decode("utf-8"))
                    if len(raw) <= MAX_PROFILE_BYTES
                    else {}
                )
                if not isinstance(old, dict) or (
                    old.get("schema_version") != SCHEMA_VERSION
                    or old.get("record_type") != kind
                    or not self._valid_payload(kind, old)
                ):
                    old = {}
            except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
                old = {}
            new = transform(old)
            envelope = {**new, "schema_version": SCHEMA_VERSION, "record_type": kind}
            _atomic_write(path, envelope)


def accelerator_runtime_info(torch_module):
    """Probe accelerators only after an accelerator device was explicitly requested."""
    torch = torch_module
    devices = []
    if not torch.cuda.is_available():
        return {"status": "probed", "backend": "unavailable", "devices": devices}
    backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
    driver_version = None
    try:
        getter = getattr(torch.cuda, "driver_version", None)
        driver_version = getter() if callable(getter) else getter
    except (RuntimeError, OSError):
        pass
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "index": index,
                "vendor": "AMD" if backend == "rocm" else "NVIDIA",
                "name": props.name,
                "architecture": getattr(props, "gcnArchName", None)
                if backend == "rocm"
                else getattr(props, "major", None) and f"sm_{props.major}{props.minor}",
                "memory_bytes": int(props.total_memory)
                if getattr(props, "total_memory", None)
                else None,
                "runtime": getattr(torch.version, "hip", None)
                if backend == "rocm"
                else getattr(torch.version, "cuda", None),
                "driver_version": driver_version,
            }
        )
    return {"status": "probed", "backend": backend, "devices": devices}


def _failure_status(detail):
    message = detail.lower()
    if any(word in message for word in ("temporarily", "transient", "try again")):
        return "failed"
    if any(
        word in message
        for word in ("unsupported", "unavailable", "requires avx", "not supported")
    ):
        return "unsupported"
    return "failed"


class _ProfileBudgetExpired(Exception):
    """Internal signal: bookkeeping consumed the budget before worker launch."""


class HardwareProfileManager:
    """Validates separate capability, kernel, and plan records; never selects a backend."""

    def __init__(self, directory=None, *, discovery=discover_hardware, software=None):
        self.store = ProfileStore(directory)
        self.discovery = discovery
        self.software = software

    def inspect(self, *, accelerator_probe=None):
        current = self.discovery(accelerator_probe=accelerator_probe)
        hardware, hardware_status = self.store.read("hardware")
        compatible = bool(
            hardware
            and hardware.get("hardware_fingerprint") == current["hardware_fingerprint"]
            and hardware.get("environment_fingerprint")
            == current["environment_fingerprint"]
        )
        return {
            "status": "hit"
            if compatible
            else (hardware_status if not hardware else "incompatible"),
            "compatible": compatible,
            "current": current,
            "stored": hardware,
        }

    def show(self, *, accelerator_probe=None):
        result = self.inspect(accelerator_probe=accelerator_probe)
        kernels, kernel_status = self.store.read("kernels")
        plans, plan_status = self.store.read("plans")
        software = self.software or software_compatibility()
        records = kernels.get("records", {}) if kernels else {}
        records = records if isinstance(records, dict) else {}
        result.update(
            kernel_records_status=kernel_status,
            kernel_records=records,
            software=software,
            software_compatibility={
                key: record.get("dependencies", {}).get("software_fingerprint")
                == software["fingerprint"]
                for key, record in records.items()
                if isinstance(record, dict)
                and isinstance(record.get("dependencies"), dict)
                and "software_fingerprint" in record.get("dependencies", {})
            },
            execution_plans_status=plan_status,
            execution_plans=plans.get("plans", {}) if plans else {},
        )
        return result

    def read_execution_plans(self):
        """Return JSON plans without triggering discovery or profiling."""
        value, status = self.store.read("plans")
        return (value.get("plans", {}) if value else {}), status

    def initialize(
        self,
        *,
        profile_jobs=(),
        budget_seconds=2.0,
        force=False,
        accelerator_probe=None,
    ):
        """Initialize records and admit workers against one total monotonic deadline.

        Discovery and durable writes are synchronous and cannot be interrupted safely.
        Their elapsed time still consumes the worker budget, including between jobs.
        Failed/timeout retries require an explicit per-job cooldown and are capped at
        two attempts per compatible record. Unsupported records never auto-retry.
        """
        started = time.monotonic()
        jobs_factory = profile_jobs if callable(profile_jobs) else None
        profile_jobs = () if jobs_factory else tuple(profile_jobs)
        if (
            not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds)
            or budget_seconds < 0
        ):
            raise ValueError("Hardware profile budget must be finite and nonnegative")
        deadline = started + float(budget_seconds)
        discovery_started = time.monotonic()
        current = self.discovery(accelerator_probe=accelerator_probe)
        discovery_seconds = time.monotonic() - discovery_started
        if jobs_factory:
            profile_jobs = tuple(jobs_factory(current))
        software = self.software or software_compatibility()
        check_started = time.monotonic()
        hardware, hw_status = self.store.read("hardware")
        if current["accelerators"].get("status") == "not_probed" and hardware:
            current["stored_accelerator_inventory"] = hardware.get(
                "accelerators", {"status": "not_probed"}
            )
        kernel, kernel_status = self.store.read("kernels")
        plans, plan_status = self.store.read("plans")
        reasons = []
        hardware_hit = bool(
            hardware
            and hardware.get("hardware_fingerprint") == current["hardware_fingerprint"]
            and hardware.get("environment_fingerprint")
            == current["environment_fingerprint"]
        )
        if not hardware_hit:
            reasons.append("hardware or execution-environment fingerprint changed")
        old_kernels = kernel.get("records", {}) if kernel else {}
        dependencies = {
            "hardware_fingerprint": current["hardware_fingerprint"],
            "software_fingerprint": software["fingerprint"],
        }
        job_dependencies = {
            job["key"]: dependencies | job.get("dependencies", {})
            for job in profile_jobs
        }
        reused, invalidated = {}, {}
        for key, record in old_kernels.items():
            expected = dependencies | job_dependencies.get(key, {})
            mismatch = [
                name
                for name, value in record.get("dependencies", {}).items()
                if name in expected and expected[name] != value
            ]
            if mismatch:
                invalidated[key] = mismatch
            else:
                reused[key] = record
        old_plans = plans.get("plans", {}) if plans else {}
        compatible_plans = {}
        invalidated_plans = {}
        plan_dependencies = dependencies | {
            "cpu_environment_fingerprint": current["cpu_environment_fingerprint"],
            "accelerator_fingerprint": current["accelerator_fingerprint"],
            "accelerator_environment_fingerprint": current[
                "accelerator_environment_fingerprint"
            ],
        }
        for key, plan in old_plans.items():
            mismatch = [
                name
                for name, value in plan.get("dependencies", {}).items()
                if name in plan_dependencies and plan_dependencies.get(name) != value
            ]
            (invalidated_plans if mismatch else compatible_plans)[key] = (
                mismatch if mismatch else plan
            )
        check_seconds = time.monotonic() - check_started
        if force:
            reused = {
                key: value
                for key, value in reused.items()
                if not any(job["key"] == key for job in profile_jobs)
            }
        write_started = time.monotonic()
        persistence_status = "available"
        try:
            if not hardware_hit or force:
                self.store.write("hardware", current)
            if invalidated or kernel_status != "valid" or force:
                self.store.update(
                    "kernels",
                    lambda old: {
                        "records": {
                            key: value
                            for key, value in old.get("records", {}).items()
                            if not any(
                                name in (dependencies | job_dependencies.get(key, {}))
                                and (dependencies | job_dependencies.get(key, {}))[name]
                                != expected
                                for name, expected in value.get(
                                    "dependencies", {}
                                ).items()
                            )
                        }
                    },
                )
            if invalidated_plans or plan_status != "valid" or force:
                self.store.update(
                    "plans",
                    lambda old: {
                        "plans": {
                            key: value
                            for key, value in old.get("plans", {}).items()
                            if not any(
                                name in plan_dependencies
                                and plan_dependencies[name] != expected
                                for name, expected in value.get(
                                    "dependencies", {}
                                ).items()
                            )
                        }
                    },
                )
        except OSError as error:
            persistence_status = f"unavailable: {error}"
        persistence_seconds = time.monotonic() - write_started
        measured_seconds = 0.0
        profile_persistence_seconds = 0.0
        remaining = max(0.0, deadline - time.monotonic())
        jobs_status = {}
        deferred_not_run = {}
        for job in profile_jobs:
            key = job["key"]
            previous_record = reused.get(key, {})
            previous_status = previous_record.get("status")
            # Failed jobs are transient only when the provider explicitly opts in.
            # Like timeout recovery, permit at most one retry after a cooldown.
            retry_delay = job.get(f"retry_{previous_status}_after_seconds")
            retry_failure = (
                previous_status in {"failed", "timed_out"}
                and isinstance(retry_delay, (int, float))
                and math.isfinite(retry_delay)
                and retry_delay >= 0
                and previous_record.get("attempt_count", 1) < 2
                and time.time() - previous_record.get("recorded_at_epoch", 0)
                >= retry_delay
            )
            cached_terminal = (
                previous_status
                in {
                    "completed",
                    "failed",
                    "unsupported",
                    "skipped",
                }
                and not retry_failure
            )
            cached_timeout = previous_status == "timed_out" and not retry_failure
            cached_not_run = (
                previous_status == "not_run_budget_exhausted"
                and not job.get("retry_when_budget_available", False)
            )
            if not force and (cached_terminal or cached_timeout or cached_not_run):
                jobs_status[key] = (
                    "reused"
                    if previous_status == "completed"
                    else f"cached_{previous_status}"
                )
                continue
            remaining = max(0.0, deadline - time.monotonic())
            if remaining <= 0:
                jobs_status[key] = "not_run_budget_exhausted"
                record = {
                    "status": "not_run_budget_exhausted",
                    "measurement": None,
                    "attempt_count": previous_record.get("attempt_count", 0),
                    "dependencies": job_dependencies.get(key, dependencies),
                    "provenance": {
                        "profile_method_version": PROFILE_METHOD_VERSION,
                        "software_fingerprint": software["fingerprint"],
                    },
                }
                reused[key] = record
                deferred_not_run[key] = record
                continue
            case_started = time.monotonic()
            attempt_count = previous_record.get("attempt_count", 0) + 1
            import subprocess

            try:
                running_record = {
                    "status": "incomplete",
                    "measurement": None,
                    "dependencies": job_dependencies.get(key, dependencies),
                    "provenance": {
                        "profile_method_version": PROFILE_METHOD_VERSION,
                        "software_fingerprint": software["fingerprint"],
                    },
                }
                persist_started = time.monotonic()
                self.store.update(
                    "kernels",
                    lambda old, key=key, record=running_record: {
                        "records": old.get("records", {}) | {key: record}
                    },
                )
                profile_persistence_seconds += time.monotonic() - persist_started
                remaining = max(0.0, deadline - time.monotonic())
                if remaining <= 0:
                    raise _ProfileBudgetExpired
                command = job["command"](remaining)
                remaining = max(0.0, deadline - time.monotonic())
                if remaining <= 0:
                    raise _ProfileBudgetExpired
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=remaining,
                    check=False,
                )
                elapsed = time.monotonic() - case_started
                measured_seconds += elapsed
                remaining = max(0.0, deadline - time.monotonic())
                if completed.returncode:
                    detail = (completed.stderr or completed.stdout)[-2000:]
                    record = {
                        "status": _failure_status(detail),
                        "error": detail,
                        "dependencies": job_dependencies.get(key, dependencies),
                    }
                else:
                    measurement = json.loads(completed.stdout)
                    record = {
                        "status": "completed",
                        "measurement": measurement,
                        "dependencies": job_dependencies.get(key, dependencies),
                    }
                reused[key] = record
                jobs_status[key] = record["status"]
            except _ProfileBudgetExpired:
                record = {
                    "status": "not_run_budget_exhausted",
                    "measurement": None,
                    "dependencies": job_dependencies.get(key, dependencies),
                    "attempt_count": previous_record.get("attempt_count", 0),
                }
                reused[key] = record
                jobs_status[key] = record["status"]
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - case_started
                measured_seconds += elapsed
                remaining = 0.0
                record = {
                    "status": "timed_out",
                    "measurement": None,
                    "dependencies": job_dependencies.get(key, dependencies),
                    "elapsed_seconds": elapsed,
                }
                reused[key] = record
                jobs_status[key] = "timed_out"
            except (OSError, json.JSONDecodeError, RecursionError) as error:
                record = {
                    "status": _failure_status(str(error)),
                    "error": str(error),
                    "dependencies": job_dependencies.get(key, dependencies),
                }
                reused[key] = record
                jobs_status[key] = record["status"]
            try:
                record.setdefault("attempt_count", attempt_count)
                record["recorded_at_epoch"] = time.time()
                record.setdefault(
                    "provenance",
                    {
                        "profile_method_version": PROFILE_METHOD_VERSION,
                        "software_fingerprint": software["fingerprint"],
                    },
                )
                if record["status"] == "not_run_budget_exhausted":
                    deferred_not_run[key] = record
                    continue
                persist_started = time.monotonic()
                self.store.update(
                    "kernels",
                    lambda old, key=key, record=record: {
                        "records": old.get("records", {}) | {key: record}
                    },
                )
                profile_persistence_seconds += time.monotonic() - persist_started
            except OSError as error:
                persistence_status = f"unavailable: {error}"
        if deferred_not_run:
            # One locked merge for all unlaunched candidates, rather than one fsync
            # per shape after the overall budget has already been consumed.
            persist_started = time.monotonic()
            try:
                self.store.update(
                    "kernels",
                    lambda old: {"records": old.get("records", {}) | deferred_not_run},
                )
            except OSError as error:
                persistence_status = f"unavailable: {error}"
            finally:
                profile_persistence_seconds += time.monotonic() - persist_started
        measurement_counts = {
            "newly_completed": sum(
                status == "completed" for status in jobs_status.values()
            ),
            "reused_completed": sum(
                status == "reused" for status in jobs_status.values()
            ),
            "failed": sum(status == "failed" for status in jobs_status.values()),
            "timed_out": sum(status == "timed_out" for status in jobs_status.values()),
            "unsupported": sum(
                status == "unsupported" for status in jobs_status.values()
            ),
            "skipped": sum(status == "skipped" for status in jobs_status.values()),
            "not_run": sum(
                status == "not_run_budget_exhausted" for status in jobs_status.values()
            ),
            "cached_failed": sum(
                status == "cached_failed" for status in jobs_status.values()
            ),
            "cached_timed_out": sum(
                status == "cached_timed_out" for status in jobs_status.values()
            ),
            "cached_unsupported": sum(
                status == "cached_unsupported" for status in jobs_status.values()
            ),
            "cached_skipped": sum(
                status == "cached_skipped" for status in jobs_status.values()
            ),
            "cached_not_run": sum(
                status == "cached_not_run_budget_exhausted"
                for status in jobs_status.values()
            ),
            "invalidated": len(invalidated),
        }
        return {
            "status": (
                "reprofile"
                if force
                else "hit"
                if hardware_hit
                and not invalidated
                and all(
                    value == "reused" or value.startswith("cached_")
                    for value in jobs_status.values()
                )
                else "miss"
            ),
            "profile_directory": str(self.store.directory),
            "hardware_status": "hit" if hardware_hit else hw_status,
            "kernel_record_status": kernel_status,
            "plan_record_status": plan_status,
            "compatibility_check_seconds": check_seconds,
            "discovery_seconds": discovery_seconds,
            "profiling_seconds": measured_seconds,
            "persistence_seconds": persistence_seconds + profile_persistence_seconds,
            "subsystem_seconds": time.monotonic() - started,
            "reused_measurement_count": measurement_counts["reused_completed"],
            "measurement_counts": measurement_counts,
            "invalidated_measurements": invalidated,
            "invalidated_plans": invalidated_plans,
            "invalidation_reasons": reasons,
            "profiling_budget_seconds": float(budget_seconds),
            "profiling_budget_exhausted": (
                time.monotonic() >= deadline and bool(profile_jobs)
            ),
            "jobs": jobs_status,
            "persistence_status": persistence_status,
            "hardware_fingerprint": current["hardware_fingerprint"],
            "environment_fingerprint": current["environment_fingerprint"],
            "software_fingerprint": software["fingerprint"],
            "hardware": current,
            "software": software,
            "effective_configuration": {
                "profile_jobs": [job["key"] for job in profile_jobs],
                "backend_selection_changed": False,
            },
        }

    def store_plan(
        self, plan_id, *, architecture, shape_class, candidate, dependencies
    ):
        """Persist a JSON-only candidate; backend selection remains caller-owned."""
        forbidden = {
            "prompt",
            "prompts",
            "activation",
            "activations",
            "kv_cache",
            "lut_contents",
        }

        def validate(value):
            if isinstance(value, dict):
                if forbidden.intersection(key.lower() for key in value):
                    raise ValueError(
                        "Execution plans cannot contain prompts, activations, KV cache, or LUT contents"
                    )
                if not all(isinstance(key, str) for key in value):
                    raise TypeError("Execution plan keys must be strings")
                for item in value.values():
                    validate(item)
            elif isinstance(value, list):
                for item in value:
                    validate(item)
            elif not isinstance(value, (str, int, float, bool, type(None))):
                raise TypeError("Execution plan values must be JSON-compatible")

        if not isinstance(plan_id, str) or not isinstance(architecture, str):
            raise TypeError("Plan ID and architecture must be strings")
        if not isinstance(dependencies, dict):
            raise TypeError("Execution plan dependencies must be a mapping")
        validate(candidate)
        validate(shape_class)
        validate(dependencies)
        record = {
            "architecture": architecture,
            "shape_class": shape_class,
            "candidate": candidate,
            "dependencies": dependencies,
            "provenance": {"schema_version": SCHEMA_VERSION},
        }
        self.store.update(
            "plans",
            lambda old: {"plans": old.get("plans", {}) | {plan_id: record}},
        )
