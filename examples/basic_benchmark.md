# Basic benchmark walkthrough

This page shows what a normal `rocm-bench` session looks like end-to-end on a
laptop or workstation. The exact numbers don't matter — what matters is that
you can produce a reproducible report in under a minute.

## 1. Detect

```bash
$ rocm-bench detect
                  rocm-bench detection
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Field               ┃ Value                               ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Backend             │ rocm                                │
│ Backend version     │ 6.2.0                               │
│ PyTorch installed   │ yes                                 │
│ PyTorch version     │ 2.4.0+rocm6.2                       │
│ CPU                 │ AMD Ryzen 9 7950X3D 16-Core         │
│ CPU cores           │ 16 phys / 32 logical                │
│ System RAM (GB)     │ 128.0                               │
└─────────────────────┴─────────────────────────────────────┘
                            GPUs
┏━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━┓
┃ # ┃ Name                       ┃ VRAM (MB) ┃ Driver    ┃
┡━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━┩
│ 0 │ AMD Radeon RX 7900 XTX     │ 24576     │ 6.2.4     │
└───┴────────────────────────────┴───────────┴───────────┘
```

## 2. Benchmark

```bash
$ rocm-bench benchmark --preset tinyllama --iterations 5 --max-new-tokens 64
                        Benchmark: tinyllama
┏━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Metric               ┃ Value                                     ┃
┡━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ preset               │ tinyllama                                 │
│ model_repo           │ TinyLlama/TinyLlama-1.1B-Chat-v1.0        │
│ backend              │ rocm                                      │
│ device               │ cuda:0                                    │
│ dtype                │ fp16                                      │
│ prompt_tokens        │ 128                                       │
│ max_new_tokens       │ 64                                        │
│ iterations           │ 5                                         │
│ tokens_per_second    │ 178.42                                    │
│ latency_ms_p50       │ 358.91                                    │
│ latency_ms_p95       │ 372.18                                    │
│ latency_ms_p99       │ 374.03                                    │
│ ttft_ms_mean         │ 5.61                                      │
│ used_mock            │ False                                     │
└──────────────────────┴───────────────────────────────────────────┘
```

## 3. Generate a shareable report

```bash
$ rocm-bench report --with-benchmark --preset tinyllama -o my_report.md
Report written to my_report.md
```

That Markdown file is safe to paste straight into a GitHub issue, a blog
post, or an internal doc — it includes the environment, the benchmark, and
the memory profile in a single block.

## 4. CI-friendly JSON

```bash
$ rocm-bench benchmark --preset tinyllama --json | jq .benchmark.tokens_per_second
178.42
```

Pipe the JSON into your CI artefacts and you have a per-commit tokens/sec
trend with five lines of YAML.
