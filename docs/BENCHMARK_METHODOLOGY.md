# Benchmark methodology

This document describes exactly what `rocm-bench benchmark` measures, why
those metrics were chosen, and what the known limitations are. The goal is
that anyone reading a `rocm-bench` report can immediately reason about
whether the numbers are comparable to theirs.

## What we measure

For each iteration of `model.generate(...)`:

1. We tokenise a synthetic prompt of approximately `--prompt-tokens` tokens.
2. We call a **warm-up generation** (`max_new_tokens=4`) before the timed loop,
   so JIT compilation, kernel autotuning, and HIP allocator warmup are
   excluded from the measurement.
3. For each of `--iterations` rounds we:
   - Start a `time.perf_counter()` timer.
   - Call `model.generate(..., do_sample=False, max_new_tokens=N)`.
   - Call `torch.cuda.synchronize()` (which on a ROCm build syncs the HIP
     stream — this is critical or numbers will be optimistically low).
   - Stop the timer.
4. We compute:
   - **Tokens / second** = `(N * iterations) / sum(latencies_seconds)`.
   - **Latency p50 / p95 / p99** via linear interpolation over the per-iteration
     wall-clock times.
   - **TTFT (time to first token, mean)** as a crude proxy: per-iteration
     latency divided by the number of new tokens. This is an *upper bound*
     on real TTFT; for true TTFT we'll add a streaming-generator path on the
     roadmap.

## What we *don't* measure (yet)

- **Real streaming TTFT.** `transformers.generate(streamer=...)` adds overhead
  and we currently don't use it. The reported TTFT is a heuristic.
- **Batched throughput.** Today we benchmark batch size 1. A `--batch-size`
  flag and a vLLM backend are on the roadmap.
- **Quantisation.** GPTQ / AWQ / FP8 paths are not yet wired up. We use
  `torch.float16` on GPU and `torch.float32` on CPU.
- **Multi-GPU.** Tensor parallel and pipeline parallel will land with the
  vLLM backend.

## Determinism

- We pass `do_sample=False`, so each iteration generates the same token sequence.
- We do not seed `torch.manual_seed` because greedy decoding is already
  deterministic; if a future preset needs sampling we'll thread a `--seed` flag.
- The synthetic prompt is constructed from a fixed string repeated to the
  requested length, so prompt content is deterministic across machines.

## Mock fallback

When PyTorch is missing, when no GPU is available, or when the requested
Hugging Face model cannot be downloaded, the benchmark module falls back to a
**deterministic synthetic benchmark** keyed on
`(preset, backend, device, prompt_tokens, max_new_tokens)`. The result is
clearly marked `"used_mock": true` in JSON and `Mock fallback used: yes` in
Markdown. This path is here so:

- The CLI never fails for "obvious" environment reasons (great for demos).
- Documentation, examples, and CI smoke tests produce realistic-shaped output.

**Never** publish or compare mock numbers — they are scaled by parameter
count and a fixed RNG seed, not by anything real.

## Reproducibility checklist

When you share a report, please include:

- The exact `rocm-bench --version`.
- The exact torch wheel (`pip show torch | grep -i version` — should contain
  e.g. `+rocm6.2` or `+cu121`).
- ROCm runtime version (`apt list --installed 2>/dev/null | grep rocm-libs`).
- The driver version (`rocm-smi --showdriverversion` or `nvidia-smi`).
- Power / cooling state (e.g. "MI300X, 750 W TDP, datacenter chassis").

All of this is captured automatically by `rocm-bench report` — just attach the
JSON output.

## How we'd like the community to use this

1. Run `rocm-bench report --with-benchmark --preset <X> -o result.md`.
2. Open an issue titled `[results] <GPU> / <preset> / <date>`.
3. Paste the Markdown.
4. Optionally PR a JSON file into a `results/` folder (planned) so we can
   build a leaderboard.

The end-state is a community-maintained, open-source alternative to vendor
marketing numbers — something AMD, the ROCm team, and downstream users can
all link to.
