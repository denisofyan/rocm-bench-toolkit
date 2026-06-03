"""Click-based CLI for rocm-bench-toolkit.

Subcommands
-----------
``rocm-bench detect``
    Print detected hardware (ROCm / CUDA / CPU) as a Rich-formatted table
    or, with ``--json``, as raw JSON.

``rocm-bench benchmark``
    Run an inference benchmark for a preset model and print the result.
    Use ``--output report.md`` to also write a Markdown file.

``rocm-bench profile``
    Snapshot system + GPU memory and print it.

``rocm-bench report``
    Combine the last detection / benchmark / profile into a single
    Markdown or JSON report. Useful when piping results into CI.

All subcommands run on CPU-only machines; benchmarks fall back to a mock
implementation when torch or the model are unavailable (see
:mod:`rocm_bench.benchmark`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from rocm_bench import __version__
from rocm_bench.benchmark import run_benchmark
from rocm_bench.detect import detect_backend
from rocm_bench.models import list_presets
from rocm_bench.profile import full_profile
from rocm_bench.report import build_payload, render

console = Console()


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Zero-config LLM benchmarking on AMD GPUs (ROCm) with CUDA / CPU fallback.",
)
@click.version_option(__version__, prog_name="rocm-bench")
def main() -> None:
    """Top-level ``rocm-bench`` group — see subcommands."""


# ---------------------------------------------------------------------------
# detect
# ---------------------------------------------------------------------------


@main.command()
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
def detect(as_json: bool) -> None:
    """Detect ROCm / CUDA / CPU backends on this machine."""
    result = detect_backend()
    if as_json:
        click.echo(json.dumps(result.to_dict(), indent=2, default=str))
        return

    table = Table(title="rocm-bench detection", show_header=True, header_style="bold magenta")
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="white")
    table.add_row("Backend", f"[bold]{result.backend}[/bold]")
    table.add_row("Backend version", str(result.backend_version or "—"))
    table.add_row("PyTorch installed", "yes" if result.torch_available else "no")
    table.add_row("PyTorch version", str(result.torch_version or "—"))
    table.add_row("CPU", str(result.cpu_brand or "—"))
    table.add_row(
        "CPU cores",
        f"{result.cpu_cores_physical or '?'} phys / {result.cpu_cores_logical or '?'} logical",
    )
    table.add_row("System RAM (GB)", str(result.system_ram_gb or "—"))
    console.print(table)

    if result.gpus:
        gpu_table = Table(title="GPUs", show_header=True, header_style="bold green")
        gpu_table.add_column("#")
        gpu_table.add_column("Name")
        gpu_table.add_column("VRAM (MB)")
        gpu_table.add_column("Driver")
        for g in result.gpus:
            gpu_table.add_row(
                str(g.index),
                g.name,
                str(g.memory_total_mb or "—"),
                str(g.driver_version or "—"),
            )
        console.print(gpu_table)

    if result.notes:
        console.print("\n[yellow]Notes:[/yellow]")
        for note in result.notes:
            console.print(f"  • {note}")


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------


@main.command()
@click.option(
    "--preset",
    type=click.Choice([p.key for p in list_presets()], case_sensitive=False),
    default="tinyllama",
    show_default=True,
    help="Model preset to benchmark.",
)
@click.option("--prompt-tokens", type=int, default=128, show_default=True)
@click.option("--max-new-tokens", type=int, default=64, show_default=True)
@click.option("--iterations", type=int, default=5, show_default=True)
@click.option(
    "--device",
    type=click.Choice(["auto", "cpu", "cuda", "rocm"], case_sensitive=False),
    default="auto",
    show_default=True,
)
@click.option(
    "--no-mock",
    is_flag=True,
    help="Fail loudly if torch / the model is unavailable (default is to fall back to a synthetic benchmark).",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
    default=None,
    help="Optional path to write a Markdown report.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit JSON to stdout instead of a table.")
def benchmark(
    preset: str,
    prompt_tokens: int,
    max_new_tokens: int,
    iterations: int,
    device: str,
    no_mock: bool,
    output: Path | None,
    as_json: bool,
) -> None:
    """Run an inference benchmark."""
    try:
        result = run_benchmark(
            preset_key=preset,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            iterations=iterations,
            prefer_device=device,
            allow_mock=not no_mock,
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Benchmark failed:[/red] {exc}")
        sys.exit(1)

    payload = build_payload(
        detection=detect_backend().to_dict(),
        benchmark=result.to_dict(),
        tool_version=__version__,
    )

    if as_json:
        click.echo(render(payload, "json"))
    else:
        table = Table(title=f"Benchmark: {result.preset}", header_style="bold magenta")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")
        for k, v in result.to_dict().items():
            if k == "notes":
                continue
            table.add_row(k, str(v))
        console.print(table)
        if result.used_mock:
            console.print("[yellow]⚠ Mock fallback was used — see 'notes' in JSON output.[/yellow]")

    if output is not None:
        output.write_text(render(payload, "markdown"), encoding="utf-8")
        console.print(f"[green]Report written to[/green] {output}")


# ---------------------------------------------------------------------------
# profile
# ---------------------------------------------------------------------------


@main.command()
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
def profile(as_json: bool) -> None:
    """Snapshot system + GPU memory."""
    prof = full_profile()
    if as_json:
        click.echo(json.dumps(prof, indent=2, default=str))
        return

    sys_table = Table(title="System", header_style="bold magenta")
    sys_table.add_column("Field", style="cyan")
    sys_table.add_column("Value", style="white")
    for k, v in prof["system"].items():
        sys_table.add_row(k, str(v))
    console.print(sys_table)

    if prof["gpu"]:
        gpu_table = Table(title="GPU", header_style="bold green")
        cols = sorted({k for g in prof["gpu"] for k in g})
        for c in cols:
            gpu_table.add_column(c)
        for g in prof["gpu"]:
            gpu_table.add_row(*[str(g.get(c, "")) for c in cols])
        console.print(gpu_table)
    else:
        console.print("[yellow]No GPU detected — host-only profile.[/yellow]")


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


@main.command()
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["json", "markdown"], case_sensitive=False),
    default="markdown",
    show_default=True,
)
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
    default=None,
    help="Optional path to write the report (otherwise stdout).",
)
@click.option("--with-benchmark/--no-benchmark", default=False, help="Include a quick benchmark.")
@click.option("--preset", default="tinyllama", show_default=True)
def report(fmt: str, output: Path | None, with_benchmark: bool, preset: str) -> None:
    """Generate a combined detection (+ optional benchmark) report."""
    detection = detect_backend()
    prof = full_profile()
    bench = None
    if with_benchmark:
        bench = run_benchmark(preset_key=preset).to_dict()

    payload = build_payload(
        detection=detection.to_dict(),
        benchmark=bench,
        profile=prof,
        tool_version=__version__,
    )
    rendered = render(payload, fmt)
    if output:
        output.write_text(rendered, encoding="utf-8")
        console.print(f"[green]Report written to[/green] {output}")
    else:
        click.echo(rendered)


if __name__ == "__main__":
    main()
