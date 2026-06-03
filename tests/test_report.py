"""Tests for :mod:`rocm_bench.report`."""

from __future__ import annotations

import json

import pytest

from rocm_bench.report import build_payload, render, render_json, render_markdown


@pytest.fixture
def sample_detection() -> dict:
    return {
        "backend": "rocm",
        "backend_version": "6.2.0",
        "torch_version": "2.4.0+rocm6.2",
        "torch_available": True,
        "gpus": [
            {
                "index": 0,
                "name": "AMD Instinct MI300X",
                "memory_total_mb": 196608,
                "memory_used_mb": 1024,
                "driver_version": "6.2.4",
                "compute_capability": None,
            }
        ],
        "cpu_brand": "AMD EPYC 9654",
        "cpu_cores_physical": 96,
        "cpu_cores_logical": 192,
        "system_ram_gb": 1536.0,
        "notes": [],
    }


@pytest.fixture
def sample_benchmark() -> dict:
    return {
        "preset": "llama-3-8b",
        "model_repo": "meta-llama/Meta-Llama-3-8B-Instruct",
        "backend": "rocm",
        "device": "cuda:0",
        "dtype": "fp16",
        "prompt_tokens": 128,
        "max_new_tokens": 128,
        "iterations": 10,
        "tokens_per_second": 152.3,
        "latency_ms_p50": 840.1,
        "latency_ms_p95": 870.5,
        "latency_ms_p99": 890.2,
        "ttft_ms_mean": 35.0,
        "used_mock": False,
        "notes": [],
    }


def test_build_payload_contains_metadata(sample_detection: dict) -> None:
    payload = build_payload(detection=sample_detection, tool_version="0.1.0")
    assert payload["tool"] == "rocm-bench-toolkit"
    assert payload["tool_version"] == "0.1.0"
    assert "generated_at" in payload
    assert payload["detection"] == sample_detection


def test_render_json_is_valid_json(sample_detection: dict, sample_benchmark: dict) -> None:
    payload = build_payload(detection=sample_detection, benchmark=sample_benchmark)
    rendered = render_json(payload)
    parsed = json.loads(rendered)
    assert parsed["detection"]["backend"] == "rocm"
    assert parsed["benchmark"]["tokens_per_second"] == 152.3


def test_render_markdown_includes_key_sections(sample_detection: dict, sample_benchmark: dict) -> None:
    payload = build_payload(detection=sample_detection, benchmark=sample_benchmark)
    md = render_markdown(payload)
    assert md.startswith("# rocm-bench report")
    assert "## Environment" in md
    assert "## Benchmark" in md
    assert "MI300X" in md
    assert "Llama-3-8B" in md or "llama-3-8b" in md


def test_render_dispatches_by_format(sample_detection: dict) -> None:
    payload = build_payload(detection=sample_detection)
    assert render(payload, "json").startswith("{")
    assert render(payload, "markdown").startswith("# rocm-bench report")
    assert render(payload, "MD").startswith("# rocm-bench report")


def test_render_rejects_unknown_format(sample_detection: dict) -> None:
    payload = build_payload(detection=sample_detection)
    with pytest.raises(ValueError):
        render(payload, "yaml")


def test_render_markdown_handles_empty_payload() -> None:
    payload = build_payload()
    md = render_markdown(payload)
    assert md.startswith("# rocm-bench report")
