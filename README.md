# rocm-bench-toolkit

[![CI](https://github.com/denisofyan/rocm-bench-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/denisofyan/rocm-bench-toolkit/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/rocm-bench-toolkit.svg)](https://pypi.org/project/rocm-bench-toolkit/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![ROCm](https://img.shields.io/badge/ROCm-6.2%2B-ED1C24.svg)](https://rocm.docs.amd.com/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

> **Zero-config LLM benchmarking on AMD GPUs — lower the ROCm adoption barrier.**
>
> `rocm-bench-toolkit` is a single-binary Python CLI that auto-detects your accelerator (ROCm, CUDA, or CPU), runs a reproducible LLM inference benchmark, and emits a clean JSON + Markdown report you can paste straight into a GitHub issue, blog post, or pull request. The goal: make "show me your MI300X numbers" a one-line command, so the ROCm ecosystem grows on evidence instead of vibes.

---

## ⚡ Quick start

```bash
pip install rocm-bench-toolkit          # core CLI; torch installed separately
# Then install the torch wheel that matches your hardware:
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2   # AMD
# (or .../cu121 for NVIDIA, .../cpu for CPU-only)

rocm-bench detect                       # show backend / GPU / driver
rocm-bench benchmark --preset tinyllama # run a tokens/sec benchmark
```

That's it — no YAML, no Docker, no JSON config.

---

## ✨ Features

- ✅ **Auto-detect** ROCm, CUDA, and CPU backends; never crashes on a bare machine.
- ✅ **MI300X / MI250X / MI210 / Radeon presets** with realistic VRAM hints.
- ✅ **Tokens/sec + latency p50/p95/p99 + TTFT** measured in a single pass.
- ✅ **JSON + Markdown reports** — paste-ready for GitHub issues and blog posts.
- ✅ **Graceful fallback**: runs end-to-end on CPU-only machines for demos and CI.
- ✅ **Tiny dependency surface** (`click`, `rich`, `psutil`, `tabulate`, `py-cpuinfo`) — torch is optional.
- 🛣️ **Roadmap**: vLLM backend, hipBLASLt micro-benchmarks, flash-attn ROCm probe, Grafana export.

---

## 🖥️ Supported hardware

| Vendor | Family            | Tested / Targeted                                 | Status        |
|--------|-------------------|---------------------------------------------------|---------------|
| AMD    | Instinct          | MI300X, MI300A, MI250X, MI250, MI210              | ⭐ Primary    |
| AMD    | Radeon            | RX 7900 XTX, RX 7900 XT, RX 7900 GRE, RX 7800 XT  | ✅ Supported  |
| AMD    | Radeon Pro / W    | W7900, W7800                                      | ✅ Supported  |
| NVIDIA | Data Center       | H100, A100, L40S                                  | ✅ Fallback   |
| NVIDIA | RTX               | RTX 4090, RTX 3090                                | ✅ Fallback   |
| —      | CPU only          | x86-64, ARM64                                     | ✅ Works      |

> ⚠️ The maintainer currently only has access to consumer NVIDIA hardware and CPU machines.
> **MI300X / MI250X validation is the #1 ask** — see the "AMD Developer Cloud" note below.

---

## 🔥 Why AMD?

ROCm is the most under-rated stack in AI infrastructure today:

- **Memory bandwidth wins.** MI300X ships with 192 GB HBM3 at 5.3 TB/s — enough to hold a 70B model *and* the KV cache for a long-context batch on a single device.
- **Open source, top to bottom.** HIP, MIOpen, hipBLASLt, RCCL, and the kernel driver all live on GitHub. Bug triage doesn't require an NDA.
- **HIP portability.** A well-written CUDA kernel ports to HIP with `hipify-perl` in minutes; torch's CUDA API surface "just works" on ROCm wheels.
- **Lower $/token at scale.** Independent benchmarks (MLPerf 4.1, AMD's own MAD numbers) show MI300X matching or beating H100 on dense inference workloads — and it's actually *available* to buy.

`rocm-bench-toolkit` exists to make those numbers reproducible by anyone with a fresh machine.

---

## 🗺️ Roadmap

- [x] CPU / CUDA / ROCm auto-detection
- [x] Tokens/sec + latency percentiles
- [x] JSON + Markdown reports
- [x] CI on Python 3.10 / 3.11 / 3.12
- [ ] vLLM backend (`--engine vllm`)
- [ ] Llama-3-70B + Mixtral-8x7B presets validated on MI300X
- [ ] hipBLASLt GEMM micro-benchmarks (matmul TFLOPS)
- [ ] Flash-attention ROCm probe (CK vs Triton)
- [ ] Multi-GPU sharding benchmark (`--world-size 8` on MI300X x8)
- [ ] Grafana / Prometheus exporter (`rocm-bench serve`)
- [ ] HF Hub upload (`rocm-bench report --push <hub-id>`) for community leaderboards

---

## 📦 Installation

### From PyPI (when published)
```bash
pip install rocm-bench-toolkit
```

### From source
```bash
git clone https://github.com/denisofyan/rocm-bench-toolkit
cd rocm-bench-toolkit
pip install -e ".[dev]"
```

### PyTorch wheel matrix

| Backend       | Command                                                                                  |
|---------------|------------------------------------------------------------------------------------------|
| AMD ROCm 6.2  | `pip install torch --index-url https://download.pytorch.org/whl/rocm6.2`                 |
| NVIDIA CUDA   | `pip install torch --index-url https://download.pytorch.org/whl/cu121`                   |
| CPU only      | `pip install torch --index-url https://download.pytorch.org/whl/cpu`                     |

If `torch` is not installed, `rocm-bench detect`, `rocm-bench profile`, and `rocm-bench report`
still work; `rocm-bench benchmark` falls back to a deterministic *mock* run so demos and CI
remain green.

---

## 🛠️ Usage

```bash
# Detect what's on the box
rocm-bench detect
rocm-bench detect --json > env.json

# Benchmark a model preset
rocm-bench benchmark --preset phi-2 --iterations 10 --max-new-tokens 128
rocm-bench benchmark --preset llama-3-8b -o llama3_mi300x.md

# Snapshot memory
rocm-bench profile --json

# One-shot combined report (great for issue templates)
rocm-bench report --with-benchmark --preset tinyllama -o report.md
```

See [`examples/`](examples/) for sample outputs, including a mocked
[MI300X result](examples/mi300x_results.md) that shows the report shape.

---

## 🧪 Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -ra
```

Tests run **without a GPU** and **without PyTorch** — every code path that
needs torch is mocked or gracefully bypassed. See
[`docs/BENCHMARK_METHODOLOGY.md`](docs/BENCHMARK_METHODOLOGY.md) for what we measure and how.

---

## 🤝 Contributing

Issues, benchmark submissions, and PRs are warmly welcomed:

1. Open an issue describing the change (or grab a "good first issue").
2. Run `ruff check` and `pytest` locally.
3. Open a PR — CI must be green.

We especially want:

- Benchmark submissions from **real MI300X / MI250 / Radeon hardware** (open a "results" issue).
- Bug reports against ROCm 6.x edge cases.
- New model presets (gated models need usage notes).

See [docs/ROCM_SETUP.md](docs/ROCM_SETUP.md) for a step-by-step ROCm 6.2 install.

---

## 🙏 Credits & Acknowledgements

`rocm-bench-toolkit` is developed in close collaboration with the broader
**AMD ROCm open-source community** — the project would not exist without the
work of the ROCm, PyTorch-ROCm, and vLLM-ROCm teams.

> **Seeking AMD Developer Cloud access for MI300X validation.**
> Real Instinct hardware would let this project publish first-party MI300X
> tokens/sec curves, validate the vLLM backend, and become the de-facto
> "post your numbers" tool for the ROCm ecosystem. If you're at AMD DevRel,
> please [open an issue](https://github.com/denisofyan/rocm-bench-toolkit/issues/new)
> or reach out — happy to coordinate.

---

## 📄 License

Apache License 2.0 — see [LICENSE](LICENSE).
