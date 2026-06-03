"""Predefined model presets for rocm-bench-toolkit.

These presets exist so users can run ``rocm-bench benchmark --preset tinyllama``
without thinking about Hugging Face repo IDs or context lengths. Each preset
declares an approximate VRAM footprint at fp16 so the CLI can warn early if
the chosen device cannot fit the model.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPreset:
    """Description of a benchmarkable model."""

    key: str
    hf_repo: str
    display_name: str
    params_b: float  # billions of parameters
    approx_vram_fp16_gb: float
    default_context: int = 2048
    notes: str = ""


PRESETS: dict[str, ModelPreset] = {
    "tinyllama": ModelPreset(
        key="tinyllama",
        hf_repo="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        display_name="TinyLlama-1.1B-Chat",
        params_b=1.1,
        approx_vram_fp16_gb=2.5,
        notes="Smallest preset; runs on a laptop or even CPU.",
    ),
    "qwen-0.5b": ModelPreset(
        key="qwen-0.5b",
        hf_repo="Qwen/Qwen2.5-0.5B-Instruct",
        display_name="Qwen2.5-0.5B-Instruct",
        params_b=0.5,
        approx_vram_fp16_gb=1.2,
        notes="Great smoke-test for ROCm/HIP wheels.",
    ),
    "phi-2": ModelPreset(
        key="phi-2",
        hf_repo="microsoft/phi-2",
        display_name="Microsoft Phi-2 (2.7B)",
        params_b=2.7,
        approx_vram_fp16_gb=6.0,
        notes="Mid-tier dense model; fits comfortably on Radeon 7900 XTX.",
    ),
    "llama-3-8b": ModelPreset(
        key="llama-3-8b",
        hf_repo="meta-llama/Meta-Llama-3-8B-Instruct",
        display_name="Llama 3 8B Instruct",
        params_b=8.0,
        approx_vram_fp16_gb=16.0,
        default_context=8192,
        notes="Requires HF gated access. Sweet spot for MI210 / MI250 / MI300X.",
    ),
}


def get_preset(key: str) -> ModelPreset:
    """Return the preset registered under *key* (case-insensitive)."""
    norm = key.strip().lower()
    if norm not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise KeyError(f"Unknown preset '{key}'. Available: {valid}")
    return PRESETS[norm]


def list_presets() -> list[ModelPreset]:
    """Return all presets sorted by parameter count."""
    return sorted(PRESETS.values(), key=lambda p: p.params_b)
