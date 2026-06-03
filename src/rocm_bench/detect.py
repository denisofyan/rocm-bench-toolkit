"""Hardware / runtime detection for rocm-bench-toolkit.

This module is the *first thing* a new user hits. It must therefore:

* Never crash. If anything fails we return a best-effort report with the
  backend set to ``"cpu"``.
* Work without PyTorch installed (used in CI on a clean machine).
* Detect AMD ROCm GPUs via ``rocm-smi`` and torch's HIP bindings.
* Detect NVIDIA GPUs via ``nvidia-smi`` and ``torch.cuda``.
* Fall back to CPU info from :mod:`cpuinfo` and :mod:`psutil`.

Public API
----------
:func:`detect_backend` — high-level dispatcher returning a :class:`DetectionResult`.
:func:`detect_rocm` — parse ``rocm-smi`` and torch.version.hip.
:func:`detect_cuda` — parse ``nvidia-smi`` and torch.version.cuda.
:func:`detect_cpu` — pure-Python fallback via psutil + py-cpuinfo.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class GPUInfo:
    """Description of a single accelerator."""

    index: int
    name: str
    memory_total_mb: int | None = None
    memory_used_mb: int | None = None
    driver_version: str | None = None
    compute_capability: str | None = None


@dataclass
class DetectionResult:
    """Top-level detection report returned by :func:`detect_backend`."""

    backend: str  # "rocm" | "cuda" | "cpu"
    backend_version: str | None = None
    torch_version: str | None = None
    torch_available: bool = False
    gpus: list[GPUInfo] = field(default_factory=list)
    cpu_brand: str | None = None
    cpu_cores_physical: int | None = None
    cpu_cores_logical: int | None = None
    system_ram_gb: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict (used by the ``report`` command)."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    """Run *cmd* and return stdout, or ``None`` if anything goes wrong."""
    if not shutil.which(cmd[0]):
        return None
    try:
        out = subprocess.run(  # noqa: S603 - trusted argv built locally
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout


def _try_import_torch() -> Any | None:
    """Import torch if available, otherwise return ``None``."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001 - any import error means "no torch"
        return None
    return torch


# ---------------------------------------------------------------------------
# ROCm
# ---------------------------------------------------------------------------


def _parse_rocm_smi(output: str) -> list[GPUInfo]:
    """Parse a *very* loose subset of ``rocm-smi`` text output.

    We deliberately keep the parser tolerant: ``rocm-smi`` formatting has
    changed several times between ROCm 5.x and 6.x. We look for lines that
    start with ``GPU[N]`` and pull a name out of any ``Card series`` /
    ``Product Name`` style key. If we cannot parse cleanly we still emit
    one :class:`GPUInfo` per ``GPU[N]`` index seen.
    """
    gpus: dict[int, GPUInfo] = {}
    for raw in output.splitlines():
        line = raw.strip()
        if not line.startswith("GPU["):
            continue
        try:
            idx = int(line.split("]", 1)[0].removeprefix("GPU["))
        except ValueError:
            continue
        gpu = gpus.setdefault(idx, GPUInfo(index=idx, name="AMD GPU"))
        lowered = line.lower()
        if "card series" in lowered or "product name" in lowered or "device name" in lowered:
            # Take the substring after the last ':' as the human name.
            if ":" in line:
                name = line.rsplit(":", 1)[-1].strip()
                if name:
                    gpu.name = name
    return list(gpus.values())


def detect_rocm() -> DetectionResult | None:
    """Return a :class:`DetectionResult` if ROCm is detected, else ``None``."""
    torch = _try_import_torch()
    hip_version: str | None = None
    torch_sees_rocm = False
    if torch is not None:
        hip_version = getattr(torch.version, "hip", None)
        # On ROCm builds, torch.cuda.is_available() returns True (HIP masquerades as CUDA).
        try:
            torch_sees_rocm = bool(hip_version) and bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            torch_sees_rocm = False

    smi_out = _run(["rocm-smi", "--showproductname"])
    gpus: list[GPUInfo] = []
    if smi_out:
        gpus = _parse_rocm_smi(smi_out)

    # If torch sees ROCm devices but rocm-smi parsing was empty, synthesise entries.
    if torch is not None and torch_sees_rocm and not gpus:
        try:
            for i in range(torch.cuda.device_count()):
                gpus.append(GPUInfo(index=i, name=torch.cuda.get_device_name(i)))
        except Exception:  # noqa: BLE001
            pass

    if not gpus and not hip_version:
        return None

    result = DetectionResult(
        backend="rocm",
        backend_version=hip_version,
        torch_version=getattr(torch, "__version__", None) if torch else None,
        torch_available=torch is not None,
        gpus=gpus,
    )
    if torch is None:
        result.notes.append("PyTorch not installed; install a ROCm wheel from pytorch.org.")
    elif not torch_sees_rocm:
        result.notes.append(
            "rocm-smi sees devices but torch.cuda.is_available() is False — "
            "you likely have a CPU-only torch build. Reinstall the ROCm wheel."
        )
    return result


# ---------------------------------------------------------------------------
# CUDA
# ---------------------------------------------------------------------------


def _parse_nvidia_smi(output: str) -> list[GPUInfo]:
    """Parse ``nvidia-smi --query-gpu=...`` CSV output."""
    gpus: list[GPUInfo] = []
    for i, raw in enumerate(output.splitlines()):
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        name = parts[0] if parts else "NVIDIA GPU"
        mem_total: int | None = None
        mem_used: int | None = None
        driver: str | None = None
        if len(parts) >= 4:
            try:
                mem_total = int(parts[1].split()[0])
                mem_used = int(parts[2].split()[0])
            except (ValueError, IndexError):
                pass
            driver = parts[3] or None
        gpus.append(
            GPUInfo(
                index=i,
                name=name,
                memory_total_mb=mem_total,
                memory_used_mb=mem_used,
                driver_version=driver,
            )
        )
    return gpus


def detect_cuda() -> DetectionResult | None:
    """Return a :class:`DetectionResult` if NVIDIA CUDA is detected."""
    torch = _try_import_torch()
    cuda_version: str | None = None
    torch_sees_cuda = False
    if torch is not None:
        # On a ROCm torch build, torch.version.cuda may also be set — exclude
        # that case by requiring hip to be unset.
        if not getattr(torch.version, "hip", None):
            cuda_version = getattr(torch.version, "cuda", None)
            try:
                torch_sees_cuda = bool(cuda_version) and bool(torch.cuda.is_available())
            except Exception:  # noqa: BLE001
                torch_sees_cuda = False

    smi_out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus: list[GPUInfo] = []
    if smi_out:
        gpus = _parse_nvidia_smi(smi_out)

    if torch is not None and torch_sees_cuda and not gpus:
        try:
            for i in range(torch.cuda.device_count()):
                gpus.append(GPUInfo(index=i, name=torch.cuda.get_device_name(i)))
        except Exception:  # noqa: BLE001
            pass

    if not gpus and not cuda_version:
        return None

    return DetectionResult(
        backend="cuda",
        backend_version=cuda_version,
        torch_version=getattr(torch, "__version__", None) if torch else None,
        torch_available=torch is not None,
        gpus=gpus,
    )


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


def detect_cpu() -> DetectionResult:
    """CPU-only detection — never fails."""
    import psutil

    brand: str | None = None
    try:
        import cpuinfo

        info = cpuinfo.get_cpu_info()
        brand = info.get("brand_raw") or info.get("brand") or None
    except Exception:  # noqa: BLE001
        brand = None

    torch = _try_import_torch()
    return DetectionResult(
        backend="cpu",
        backend_version=None,
        torch_version=getattr(torch, "__version__", None) if torch else None,
        torch_available=torch is not None,
        gpus=[],
        cpu_brand=brand,
        cpu_cores_physical=psutil.cpu_count(logical=False),
        cpu_cores_logical=psutil.cpu_count(logical=True),
        system_ram_gb=round(psutil.virtual_memory().total / (1024**3), 2),
    )


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def detect_backend() -> DetectionResult:
    """Return the best detected backend (ROCm > CUDA > CPU).

    Always returns a :class:`DetectionResult`; never raises. The CPU fields
    (brand, cores, RAM) are populated on every result so that downstream
    reports always show host context.
    """
    cpu = detect_cpu()

    for detector in (detect_rocm, detect_cuda):
        try:
            result = detector()
        except Exception as exc:  # noqa: BLE001
            cpu.notes.append(f"{detector.__name__} raised {type(exc).__name__}: {exc}")
            continue
        if result is None:
            continue
        # Enrich GPU result with host CPU/RAM info.
        result.cpu_brand = cpu.cpu_brand
        result.cpu_cores_physical = cpu.cpu_cores_physical
        result.cpu_cores_logical = cpu.cpu_cores_logical
        result.system_ram_gb = cpu.system_ram_gb
        return result

    return cpu
