"""Inference benchmark runner.

The benchmark module is intentionally robust to missing dependencies:

* If PyTorch is not installed, or no GPU is available, we fall back to a
  *mock* benchmark that still produces a well-shaped :class:`BenchmarkResult`
  with deterministic synthetic numbers. This keeps the CLI usable for demos,
  documentation generation, and CI smoke tests.
* If the requested HF model cannot be downloaded (no internet / no auth),
  we again fall back to the mock path and add a note in the result.

Real benchmarks measure:

* Tokens/sec (decode throughput).
* End-to-end latency percentiles (p50 / p95 / p99) per generation.
* Time to first token (TTFT) when applicable.
"""

from __future__ import annotations

import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from rocm_bench.models import ModelPreset, get_preset


@dataclass
class BenchmarkResult:
    """Structured benchmark output, JSON-friendly via :meth:`to_dict`."""

    preset: str
    model_repo: str
    backend: str
    device: str
    dtype: str
    prompt_tokens: int
    max_new_tokens: int
    iterations: int
    tokens_per_second: float
    latency_ms_p50: float
    latency_ms_p95: float
    latency_ms_p99: float
    ttft_ms_mean: float | None = None
    used_mock: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for ``json.dumps``."""
        return asdict(self)


def _percentile(values: list[float], pct: float) -> float:
    """Return the *pct*-th percentile of *values* (0 <= pct <= 100)."""
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _try_import_torch() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return None
    return torch


def _select_device(torch: Any | None, prefer: str = "auto") -> tuple[str, str]:
    """Return (backend, device_string) given torch + a user preference."""
    if torch is None:
        return "cpu", "cpu"
    if prefer in {"cpu"}:
        return "cpu", "cpu"
    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        cuda_available = False
    hip = getattr(torch.version, "hip", None)
    if cuda_available:
        return ("rocm" if hip else "cuda"), "cuda:0"
    return "cpu", "cpu"


def _mock_benchmark(
    preset: ModelPreset,
    backend: str,
    device: str,
    prompt_tokens: int,
    max_new_tokens: int,
    iterations: int,
    reason: str,
) -> BenchmarkResult:
    """Generate a deterministic synthetic benchmark result.

    Used when torch / a model / a GPU is unavailable but we still want the
    pipeline to produce valid output (CI, docs, demos).
    """
    rng = random.Random(hash((preset.key, backend, device, prompt_tokens, max_new_tokens)) & 0xFFFFFFFF)
    # Scale fake throughput so larger models look slower; GPUs faster than CPU.
    base = 8.0 if backend == "cpu" else 80.0 / max(preset.params_b, 0.5)
    latencies = [max(1.0, (max_new_tokens / base) * 1000.0 * (0.9 + rng.random() * 0.2)) for _ in range(iterations)]
    tput = (max_new_tokens * iterations) / (sum(latencies) / 1000.0)
    return BenchmarkResult(
        preset=preset.key,
        model_repo=preset.hf_repo,
        backend=backend,
        device=device,
        dtype="fp16-mock",
        prompt_tokens=prompt_tokens,
        max_new_tokens=max_new_tokens,
        iterations=iterations,
        tokens_per_second=round(tput, 2),
        latency_ms_p50=round(_percentile(latencies, 50), 2),
        latency_ms_p95=round(_percentile(latencies, 95), 2),
        latency_ms_p99=round(_percentile(latencies, 99), 2),
        ttft_ms_mean=round(latencies[0] * 0.15, 2),
        used_mock=True,
        notes=[f"Mock benchmark used: {reason}"],
    )


def run_benchmark(
    preset_key: str = "tinyllama",
    *,
    prompt_tokens: int = 128,
    max_new_tokens: int = 64,
    iterations: int = 5,
    prefer_device: str = "auto",
    allow_mock: bool = True,
) -> BenchmarkResult:
    """Run an inference benchmark and return a :class:`BenchmarkResult`.

    Parameters
    ----------
    preset_key:
        Key into :data:`rocm_bench.models.PRESETS`.
    prompt_tokens:
        Length of the synthetic prompt fed to the model.
    max_new_tokens:
        Number of tokens to generate per iteration.
    iterations:
        Number of generation passes used to compute percentiles.
    prefer_device:
        ``"auto"`` (default), ``"cpu"``, ``"cuda"``, or ``"rocm"`` —
        ``rocm`` is treated like ``cuda`` because HIP exposes the cuda API.
    allow_mock:
        If ``True`` (default) we fall back to a synthetic benchmark when
        torch / a GPU / the HF model are unavailable.

    Notes
    -----
    The function never raises for "environment" problems (no GPU, no torch,
    no internet) when ``allow_mock=True``. It *does* raise :class:`KeyError`
    for an unknown preset key.
    """
    preset = get_preset(preset_key)
    torch = _try_import_torch()
    backend, device = _select_device(torch, prefer=prefer_device)

    if torch is None:
        if not allow_mock:
            raise RuntimeError("PyTorch is not installed; cannot run a real benchmark.")
        return _mock_benchmark(
            preset, backend, device, prompt_tokens, max_new_tokens, iterations,
            reason="PyTorch is not installed.",
        )

    # Try to load the real model. Any failure -> mock fallback.
    try:
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
        )
    except Exception as exc:  # noqa: BLE001
        if not allow_mock:
            raise
        return _mock_benchmark(
            preset, backend, device, prompt_tokens, max_new_tokens, iterations,
            reason=f"transformers import failed: {exc}",
        )

    try:
        tokenizer = AutoTokenizer.from_pretrained(preset.hf_repo)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(preset.hf_repo, torch_dtype=dtype).to(device)
        model.eval()
    except Exception as exc:  # noqa: BLE001
        if not allow_mock:
            raise
        return _mock_benchmark(
            preset, backend, device, prompt_tokens, max_new_tokens, iterations,
            reason=f"model load failed: {exc}",
        )

    # Build a synthetic prompt of approximately *prompt_tokens* tokens.
    prompt = ("Hello world. " * max(1, prompt_tokens // 3))[: prompt_tokens * 8]
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    latencies: list[float] = []
    ttfts: list[float] = []
    # Warm-up
    try:
        _ = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    except Exception as exc:  # noqa: BLE001
        if not allow_mock:
            raise
        return _mock_benchmark(
            preset, backend, device, prompt_tokens, max_new_tokens, iterations,
            reason=f"warm-up generate failed: {exc}",
        )

    for _ in range(iterations):
        t0 = time.perf_counter()
        try:
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        except Exception as exc:  # noqa: BLE001
            if not allow_mock:
                raise
            return _mock_benchmark(
                preset, backend, device, prompt_tokens, max_new_tokens, iterations,
                reason=f"generate failed: {exc}",
            )
        # Synchronise on GPU before stopping the timer.
        if device.startswith("cuda"):
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
        # crude TTFT estimate: 1 forward pass
        ttfts.append(latencies[-1] / max(1, out.shape[-1] - inputs["input_ids"].shape[-1]))

    total_new_tokens = max_new_tokens * iterations
    tput = total_new_tokens / (sum(latencies) / 1000.0)
    return BenchmarkResult(
        preset=preset.key,
        model_repo=preset.hf_repo,
        backend=backend,
        device=device,
        dtype="fp16" if device.startswith("cuda") else "fp32",
        prompt_tokens=prompt_tokens,
        max_new_tokens=max_new_tokens,
        iterations=iterations,
        tokens_per_second=round(tput, 2),
        latency_ms_p50=round(_percentile(latencies, 50), 2),
        latency_ms_p95=round(_percentile(latencies, 95), 2),
        latency_ms_p99=round(_percentile(latencies, 99), 2),
        ttft_ms_mean=round(statistics.fmean(ttfts), 2),
        used_mock=False,
    )
