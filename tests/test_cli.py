"""End-to-end CLI tests using Click's :class:`CliRunner`.

All tests must pass on a CPU-only runner without PyTorch installed.
"""

from __future__ import annotations

import json

from click.testing import CliRunner

from rocm_bench.cli import main


def test_cli_help_exits_zero() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "Zero-config LLM benchmarking" in result.output


def test_cli_version_exits_zero() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "rocm-bench" in result.output


def test_detect_text_runs() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["detect"])
    assert result.exit_code == 0, result.output
    assert "Backend" in result.output


def test_detect_json_is_parseable() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["detect", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert "backend" in payload
    assert payload["backend"] in {"rocm", "cuda", "cpu"}


def test_profile_text_runs() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["profile"])
    assert result.exit_code == 0, result.output


def test_profile_json_is_parseable() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["profile", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert "system" in payload
    assert "gpu" in payload


def test_benchmark_falls_back_to_mock_on_cpu_machine() -> None:
    """With no torch/GPU available, the benchmark should mock-succeed."""
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["benchmark", "--preset", "tinyllama", "--iterations", "2", "--max-new-tokens", "8", "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["benchmark"]["preset"] == "tinyllama"
    assert payload["benchmark"]["iterations"] == 2
    # tokens_per_second must always be a positive float (real or mock).
    assert payload["benchmark"]["tokens_per_second"] > 0


def test_report_markdown_renders() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["report", "--format", "markdown"])
    assert result.exit_code == 0, result.output
    assert "# rocm-bench report" in result.output


def test_report_writes_to_file(tmp_path) -> None:
    runner = CliRunner()
    target = tmp_path / "report.md"
    result = runner.invoke(main, ["report", "--format", "markdown", "--output", str(target)])
    assert result.exit_code == 0, result.output
    assert target.exists()
    assert "# rocm-bench report" in target.read_text()
