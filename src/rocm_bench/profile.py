"""Memory profiling utilities.

We expose two kinds of profile:

* :func:`profile_system` — pure-Python view of host RAM and CPU load.
* :func:`profile_gpu` — VRAM totals/used per GPU, via torch when available
  and otherwise via ``rocm-smi`` / ``nvidia-smi`` text parsing.

All functions return plain dicts so they can be merged directly into the
report JSON.
"""

from __future__ import annotations

import shutil
import subprocess
from typing import Any


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        out = subprocess.run(  # noqa: S603
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    return out.stdout if out.returncode == 0 else None


def profile_system() -> dict[str, Any]:
    """Return current host RAM / CPU utilisation."""
    import psutil

    vm = psutil.virtual_memory()
    return {
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_percent": vm.percent,
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "load_avg": list(psutil.getloadavg()) if hasattr(psutil, "getloadavg") else None,
    }


def _profile_gpu_via_torch() -> list[dict[str, Any]] | None:
    """Return per-GPU memory info via torch, or ``None`` if unavailable."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return None
    try:
        if not torch.cuda.is_available():
            return None
    except Exception:  # noqa: BLE001
        return None

    gpus: list[dict[str, Any]] = []
    try:
        count = torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        return None
    for i in range(count):
        try:
            props = torch.cuda.get_device_properties(i)
            mem_total = getattr(props, "total_memory", 0)
            mem_reserved = torch.cuda.memory_reserved(i)
            mem_allocated = torch.cuda.memory_allocated(i)
        except Exception:  # noqa: BLE001
            mem_total = mem_reserved = mem_allocated = 0
        gpus.append(
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "memory_total_mb": int(mem_total / (1024**2)),
                "memory_reserved_mb": int(mem_reserved / (1024**2)),
                "memory_allocated_mb": int(mem_allocated / (1024**2)),
                "source": "torch",
            }
        )
    return gpus


def _profile_gpu_via_rocm_smi() -> list[dict[str, Any]] | None:
    out = _run(["rocm-smi", "--showmeminfo", "vram", "--json"])
    if not out:
        return None
    # Try JSON first.
    try:
        import json

        data = json.loads(out)
    except Exception:  # noqa: BLE001
        return None
    gpus: list[dict[str, Any]] = []
    for key, val in data.items():
        if not isinstance(val, dict):
            continue
        try:
            idx = int("".join(c for c in key if c.isdigit()) or 0)
        except ValueError:
            idx = 0
        total = used = None
        for k, v in val.items():
            kl = k.lower()
            if "total" in kl and isinstance(v, (int, str)):
                try:
                    total = int(int(v) / (1024**2))
                except (ValueError, TypeError):
                    pass
            elif "used" in kl and isinstance(v, (int, str)):
                try:
                    used = int(int(v) / (1024**2))
                except (ValueError, TypeError):
                    pass
        gpus.append(
            {
                "index": idx,
                "name": "AMD GPU",
                "memory_total_mb": total,
                "memory_used_mb": used,
                "source": "rocm-smi",
            }
        )
    return gpus or None


def _profile_gpu_via_nvidia_smi() -> list[dict[str, Any]] | None:
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return None
    gpus: list[dict[str, Any]] = []
    for i, raw in enumerate(out.splitlines()):
        parts = [p.strip() for p in raw.split(",")]
        if not parts or not parts[0]:
            continue
        name = parts[0]
        try:
            mem_total = int(parts[1])
            mem_used = int(parts[2])
        except (ValueError, IndexError):
            mem_total = mem_used = 0
        gpus.append(
            {
                "index": i,
                "name": name,
                "memory_total_mb": mem_total,
                "memory_used_mb": mem_used,
                "source": "nvidia-smi",
            }
        )
    return gpus or None


def profile_gpu() -> list[dict[str, Any]]:
    """Return per-GPU memory info from the best available source.

    Order of preference: torch (real allocator state) -> ``rocm-smi`` ->
    ``nvidia-smi``. Returns an empty list if nothing is available.
    """
    for fn in (_profile_gpu_via_torch, _profile_gpu_via_rocm_smi, _profile_gpu_via_nvidia_smi):
        result = fn()
        if result:
            return result
    return []


def full_profile() -> dict[str, Any]:
    """Bundle :func:`profile_system` and :func:`profile_gpu` into one dict."""
    return {"system": profile_system(), "gpu": profile_gpu()}
