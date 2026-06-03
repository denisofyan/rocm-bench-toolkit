"""Tests for :mod:`rocm_bench.detect`.

These tests must pass on a vanilla CI runner with no GPU and (optionally)
without PyTorch installed.
"""

from __future__ import annotations

from unittest.mock import patch

from rocm_bench import detect


def test_detect_cpu_never_raises() -> None:
    """``detect_cpu`` must always return a valid CPU report."""
    result = detect.detect_cpu()
    assert result.backend == "cpu"
    assert result.cpu_cores_logical is not None
    assert result.cpu_cores_logical >= 1
    assert result.system_ram_gb is not None
    assert result.system_ram_gb > 0
    # JSON-serialisable
    assert isinstance(result.to_dict(), dict)


def test_detect_backend_returns_result_without_gpu() -> None:
    """On a CPU-only machine ``detect_backend`` falls back to ``"cpu"``."""
    with patch.object(detect, "_run", return_value=None), \
         patch.object(detect, "_try_import_torch", return_value=None):
        result = detect.detect_backend()
    assert result.backend == "cpu"
    assert result.gpus == []
    assert result.torch_available is False


def test_detect_rocm_returns_none_without_anything() -> None:
    """``detect_rocm`` returns ``None`` if neither rocm-smi nor torch.hip exist."""
    with patch.object(detect, "_run", return_value=None), \
         patch.object(detect, "_try_import_torch", return_value=None):
        assert detect.detect_rocm() is None


def test_detect_cuda_returns_none_without_anything() -> None:
    """``detect_cuda`` returns ``None`` when nvidia-smi and torch.cuda are both absent."""
    with patch.object(detect, "_run", return_value=None), \
         patch.object(detect, "_try_import_torch", return_value=None):
        assert detect.detect_cuda() is None


def test_parse_rocm_smi_extracts_indices() -> None:
    """The ROCm SMI parser tolerates real-world output formatting."""
    sample = """
========================ROCm System Management Interface========================
================================ Product Info ==================================
GPU[0]		: Card series: 		AMD Instinct MI300X
GPU[0]		: Card model: 		0x74a1
GPU[1]		: Card series: 		AMD Instinct MI300X
================================================================================
"""
    gpus = detect._parse_rocm_smi(sample)
    assert len(gpus) == 2
    assert gpus[0].index == 0
    assert "MI300X" in gpus[0].name
    assert gpus[1].index == 1


def test_parse_nvidia_smi_extracts_rows() -> None:
    """The NVIDIA SMI parser converts CSV rows into GPUInfo objects."""
    sample = "NVIDIA H100 80GB HBM3, 81920, 1024, 535.104.05\nNVIDIA H100 80GB HBM3, 81920, 2048, 535.104.05"
    gpus = detect._parse_nvidia_smi(sample)
    assert len(gpus) == 2
    assert gpus[0].name.startswith("NVIDIA H100")
    assert gpus[0].memory_total_mb == 81920
    assert gpus[1].memory_used_mb == 2048
    assert gpus[0].driver_version == "535.104.05"


def test_detect_rocm_synthesises_from_torch_when_smi_missing() -> None:
    """If rocm-smi is missing but torch sees ROCm devices, we still report them."""

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 1

        @staticmethod
        def get_device_name(i: int) -> str:
            return "AMD Instinct MI300X"

    class _FakeVersion:
        hip = "6.2.0"
        cuda = "6.2.0"  # ROCm torch reports cuda too

    class _FakeTorch:
        __version__ = "2.4.0+rocm6.2"
        cuda = _FakeCuda()
        version = _FakeVersion()

    with patch.object(detect, "_run", return_value=None), \
         patch.object(detect, "_try_import_torch", return_value=_FakeTorch()):
        result = detect.detect_rocm()
    assert result is not None
    assert result.backend == "rocm"
    assert result.backend_version == "6.2.0"
    assert len(result.gpus) == 1
    assert "MI300X" in result.gpus[0].name
