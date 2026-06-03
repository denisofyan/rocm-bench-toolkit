"""rocm-bench-toolkit: zero-config LLM benchmarking on AMD GPUs.

This package provides a CLI (``rocm-bench``) and library modules for:

* Detecting available accelerators (ROCm / CUDA / CPU).
* Running reproducible inference benchmarks against small or large LLMs.
* Profiling memory usage (GPU VRAM + system RAM).
* Emitting structured reports (JSON + Markdown) suitable for sharing.

The package is designed so that the ``detect`` and ``report`` subcommands
run without a GPU (or even without PyTorch installed) — heavy dependencies
are imported lazily inside the functions that need them.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]
