# Findings and spend log (2026-11-30, updated 2026-12-03)

Everything below is from the run logs in `results/`; where something is an estimate or a guess it says so.

## State

- Stage 0 (weights into a Modal Volume, CPU): done.
- Stage 1 (L4, Qwen3-0.6B plumbing): done, the full harness path works (`results/l4_smoke/1130_134557/`).
- Stage 2 (RTX PRO 6000, Qwen3-32B): **measured on 2026-12-03**: run `1203_112853` (main grid) + run `1203_135000_rep` (completion: the one point missing in the main run, `B_isl8000`, and repeats of three anchor points). Result: **NVFP4 and BF16 on all 18 grid points, 18 NVFP4/BF16 ratios** (`results/rtx6000/1203_112853/`, `results/rtx6000/1203_135000_rep/`, full tables in their `REPORT.md`).
  The FP4 gate passed (FP4 GEMM = 89% of GPU time in the NVFP4 profile, no Marlin fallback). See Finding 3.
- Stage 3 (B200): not run. Not required for the main result: a 32B NVFP4 model (~21 GB) fits one RTX PRO 6000 (96 GB), which is the cheaper and more common serving card for it.

## Finding 1: cold FlashInfer fp4_gemm autotune does not finish in an hour on RTX PRO 6000

vLLM 0.34.0 + FlashInfer 0.7.3, Qwen3-32B-NVFP4, one RTX PRO 6000 Blackwell Server Edition (sm_120), CUDA graphs on, default settings.

- During server startup vLLM tunes the FP4 GEMM (`[AutoTuner]: Tuning fp4_gemm`). One pass = 21 profiles x ~6.4 s = ~2 min 10 s.
- Run `1130_141323` (autotune on, 15 min wait limit): server not ready after 15 min. Cost $0.778.
- Run `1130_144016` (autotune on, 60 min wait limit): ~27 passes in 3572 s, still tuning, stopped by the harness with `TimeoutError: server not ready`. Cost $3.053. No measurements. Logs: `results/rtx6000/1130_144016_autotune_timeout/run.log`.
- Nothing reached disk (`/cache/flashinfer_autotune` stayed empty for the whole hour, checked inside the container). **Corrected on 12-03:** the reason is not "written only at the end"; see Finding 2b: on this GPU the autotuner produces no winners at all.
- The number of unique FP4 GEMM shapes in this model is about 4 (qkv, o_proj, gate_up, down), so ~27 passes is far more than expected. Explanation found on 12-03 (Finding 2b): nothing is cached, so every call tunes again.
- Relevant vLLM knobs found in `vllm/envs.py`: `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR`, `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS` (e.g. `fp4_gemm`).
- Consequence for the measurement: running with autotune skipped gives a **lower bound** for NVFP4 (default tactic instead of a tuned one); BF16 has no such step.

## Finding 2b: on RTX PRO 6000 (sm_120) the FlashInfer fp4_gemm autotune yields no winners (measured 2026-12-03)

- vLLM 0.34 + FlashInfer 0.7.3 use FlashInfer's managed (v2) autotune store here. In the 40 minute run and in the later test runs the store directory never appeared on disk, not even after a complete pass of 21 profiles.
- To see why, a hook (`nvfp4/fi_persist_hook.py`, loaded through a `.pth` file in the image) forced vLLM onto the legacy (v1) cache path and logged the autotuner's state every 20 s. Result during and after full passes: `dirty=False seq=0 cache=0 winners=0`. The autotuner holds its lock for the whole pass (`lock_free=False`) and **stores nothing** when the pass ends.
- So there is nothing to persist: every `fp4_gemm` call re-tunes from scratch, which is why one server start needs ~27 passes of ~2 min. Hypothesis (**not verified**; the later debug run did not support the "every tactic fails with an exception" version, see below): FlashInfer falls back to its default tactic because no candidate yields a winner.
- **Debug-log run (2026-12-03, $0.27, `NVFP4_PROFILE=rtx6000_tune FI_DEBUG=1`): inconclusive.** With the FlashInfer logger forced to DEBUG the server log contained **0** lines with `failure while profiling`, i.e. no tactic exceptions were logged, and the hook's heartbeat still showed `winners=0` after complete passes. So the hypothesis "every tactic fails with an exception" is **not supported**; either the DEBUG level did not reach that logger (the message "enable debug logs to see details" kept being printed, and the hook's confirmation line was not visible in the sidecar excerpt) or something else leaves the cache empty (e.g. no tactic is valid: "Skipped 32-33 unsupported tactics" per profile). The full server log was not kept, so this cannot be settled from the data. `bench_main.py` now copies the server log to `results/.../server_<precision>.log` when `FI_DEBUG` is set; one more run (~$0.3) would settle it. Not run.
- **Update 2026-12-07 (see `repro/RESULTS.md`):** FlashInfer's logger is not reachable via `logging.getLogger("flashinfer.jit")` (a standalone Logger instance); the DEBUG level is set by `FLASHINFER_LOGGING_LEVEL=debug`. The `FI_DEBUG` debug-log run above therefore most likely never raised the level, so its "0 failure lines" does not rule out tactic exceptions. In a standalone repro (stock FlashInfer 0.7.3 and 0.7.6.post1, no vLLM, no hook) every tactic raised (first: no nvcc, then: no CUDA headers, both defects of that repro image) and the autotuner ended with `cache=0 winners=0` silently. Not yet shown for the vLLM image.
- Consequence: `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=fp4_gemm` probably costs no performance (the default tactic is what runs anyway), but this is an inference, not a measurement. Stage 2 below was run with the skip; the autotuned number was never obtained.
- The hook is still installed by `common.build_image` but switched off for the measurement run (`FI_PERSIST_DIR` empty), so it cannot influence the numbers. It would only be useful on a GPU where the autotuner does produce winners (not checked on B200).
- Cost of this investigation: about $3.5 (see the spend table).

## Finding 2: bugs that would have silently corrupted or wasted the B200 run (all found on L4, all fixed)

1. The slim image has no `pkill` (`/bin/sh: pkill: not found`), so vLLM servers were never killed between precisions. The second server could not bind the port, and the harness measured the first server under the "NVFP4" label (BF16 and "NVFP4" differed by 0.6%, just above the 0.5% same-number detector). Fixed: kill via `psutil`, `procps` in the image, port/GPU-memory freed before the next server, served-model path checked before every server use and every bench.
2. The FP4-kernel regex matched `sm100`/`sm120`, so plain BF16 GEMMs (`nvjet_sm100_*`) would have been counted as FP4 and the gate would have passed on a fallback. Fixed to FP4-specific names only.
3. FlashInfer kernels were disabled in the image ("FlashInfer kernels are disabled: flashinfer-cubin is not installed ..."). Fixed with `flashinfer-jit-cache` (prebuilt for sm_89/sm_100a/sm_120f) + ninja + visible nvcc; the image build fails if `has_flashinfer()` is false.
4. An invalid bench (failed requests / wrong output length) was written to the same file that a restart treats as a finished point. Fixed: invalid results go to `*.json.invalid`.
5. vLLM 0.34 enables the torch profiler with `--profiler-config`, not `VLLM_TORCH_PROFILER_DIR`; `--disable-log-requests` no longer exists.
6. A `.remote()` call was cancelled when the client lost its connection, and a preempted container is restarted from scratch by Modal. Fixed: `spawn()` + resumable run folders (`results/<profile>_<run_id>/`) + cumulative budget across restarts.
7. Containers have little CPU by default and the busiest core hit 100% in most L4 runs (H2d check). Real profiles now request 8 cores.

## Finding 3: stage 2 result, RTX PRO 6000, Qwen3-32B NVFP4 vs BF16 (run `1203_112853`)

Setup: vLLM 0.34.0, FlashInfer 0.7.3, one RTX PRO 6000 Blackwell Server Edition, CUDA graphs on, `fp4_gemm` autotune skipped (Finding 2b), NVFP4 and BF16 each served by its own server, grid order shuffled. NVFP4 was measured in the first pass, BF16 in two passes (second pass resumed the same run folder with `NVFP4_RESUME_RUN=1203_112853`; hence `restarts: 1` and `truncated: true` in the summary).

- **Decode-bound shapes without queueing (ShareGPT C=1..256, A_c1/c8/c32, B_isl512): NVFP4/BF16 = 1.90-2.16x**, which is the published 1.9-2.1x range. ShareGPT: C=1 1.93, C=8 1.90, C=32 2.07, C=64 2.10, C=128 1.95, C=256 2.01.
- **Prefill-only (C slice, ISL 4096, OSL 1): 2.76-2.99x** (TTFT 797 vs 267 ms at C=1). Prefill is compute-bound, where FP4 tensor cores help most.
- **Points with BF16 queueing: 2.64-3.28x** (A_c64 3.22, A_c128 3.11, B_isl2048 3.28, B_isl4096 2.64). This is not a pure kernel speed-up: BF16 has a 3.5x smaller KV cache (67,584 vs 236,544 tokens; max concurrency 8.25x vs 28.9x at 8192), so 32 x 2200 tokens or 64-128 x 1300 tokens do not fit and requests wait (BF16 `waiting_max` 23-103). They show the memory benefit on top of the speed. Report them separately from the clean ratios.
- `B_isl8000` was cut off in the main run by the budget cap and measured in the completion run, both precisions in the same run: NVFP4 138.5 tok/s (131.6 in the main run), BF16 51.6 tok/s, TTFT 49.6 s (queueing: 29 of 32 requests fit, the rest wait), **ratio 2.68** (2.55 against the main run's NVFP4 number). Memory-effect regime like the other long-context points.
- **Repeats (completion run, same server config, same grid parameters).** Three anchor points, original measurement + repeats (n = 2-3 per precision, so these are spreads, not confidence intervals):

  | point | BF16 tok/s | NVFP4 tok/s | ratio per repeat | spread of tok/s (CV) |
  |---|---|---|---|---|
  | A_c1 (n=2) | 21.0, 21.1 | 40.8, 41.3 | 1.94, 1.95 | BF16 0.3%, NVFP4 0.7% |
  | ShareGPT C=32 (n=3) | 489.0, 481.9, 489.5 | 1011.2, 1015.7, 1050.4 | 2.07, 2.11, 2.15 | BF16 0.7%, NVFP4 1.7% |
  | C_c1, prefill-only (n=3) | 1.3, 1.3, 1.3 | 3.7, 3.1, 3.8 | 2.99, 2.44, 3.00 (TTFT ratio 2.99, 2.45, 3.00) | BF16 0.2%, NVFP4 9% |

  Throughput is reproducible to ~1-2% on the decode points, so the 1.9-2.1x claim is not noise. **TTFT is the noisy metric**: ShareGPT C=32 TTFT CV 28% (BF16) / 20% (NVFP4), A_c1 BF16 TTFT 207 vs 142 ms; quote TTFT only as an order of magnitude. The prefill-only point is the noisiest for NVFP4 (24 one-token requests, TTFT 264-324 ms): report it as "about 2.4-3.0x", and prefer TTFT over tok/s there.
- **TTFT under load (load run `1203_150545`, 2026-12-03, $1.77): the mean is unstable, the median is not.** ShareGPT at C=64/128/256, two repeats per precision on top of the main run, with per-request TTFTs saved (`results/rtx6000/1203_150545_load/ANALYSIS.md`, script `nvfp4/analyze_load.py`). Throughput NVFP4/BF16 is 1.95-2.13x in all nine pairs (BF16 818-819, 1203-1221, 1287-1297 tok/s; spread <2%).

  | C | mean TTFT BF16/NVFP4 (main, r2, r3) | median TTFT BF16/NVFP4 (r2, r3) | p99 ratio (r2, r3) |
  |---|---|---|---|
  | 64 | 3.1, 2.3, 2.5 | 2.0, 2.0 | 2.6, 3.1 |
  | 128 | 2.3, 2.8, 2.8 | 1.9, 2.1 | 4.1, 7.8 |
  | 256 | **13.1, 10.9, 21.4** | **28.7, 30.0** | 5.4, 20.1 |

  At C=256 BF16 is reproducible: mean TTFT 8607 / 8488 / 8642 ms, median 9.4 s, waiting 151-160. NVFP4 is bimodal around its own KV capacity (236,544 tokens): in two of three runs a queue formed (waiting 93, 121; mean TTFT 657, 782 ms), in one it did not (waiting 0; 403 ms). So the **mean ratio ranges 11-21x and should not be quoted as one number**. The **median per-request TTFT is stable**: NVFP4 331 / 314 ms in the repeats (queue and no queue), BF16 9492 / 9429 ms, i.e. about 30x. The p99 ratio is as unstable as the mean (5.4-20x) because NVFP4's tail depends on whether a queue formed. Caveats: the main run has means only, so medians are n=2 per precision; the benchmark is closed-loop with all C requests sent at t=0, so part of the TTFT is the start burst; this is a single model/GPU/dataset. At C=64/128 the TTFT gap is only 2-3x (no real saturation), so "latency explodes" is specific to the point where BF16's smaller KV cache (67,584 tokens) fills up. The mechanism (larger KV capacity gives shorter queues, so lower TTFT) is documented for KV-cache quantisation; LMSYS warns that such gains include queueing/admission and are not faster prefill. Not found in a quick search: a direct 4-bit-weights-vs-BF16 TTFT-at-saturation measurement.
- BF16 `A_c8` TTFT 1137 ms vs 115 ms for NVFP4 is **not** a single outlier or a warm-up artifact: the whole BF16 distribution is shifted (median 1230 ms, std 411 ms) and the point sits on the BF16 queueing trend (TTFT 207 ms at C=1, 1137 at C=8, 2886 at C=32). Hypothesis (not verified, no per-request times were saved): the 8 requests of each wave start together and BF16 prefills ~8k tokens at once (about 1.6 s at its ~5k tok/s prefill rate), while NVFP4 is ~3x faster at prefill. TTFT at C>=8 is queue-dependent; throughput ratios are not affected by this.
- **CPU / client limits.** The report used to show the *peak* of the busiest CPU core (100% in most points: one sample, usually the start of a bench). The honest number is the *mean over the run* of the busiest core: **8-17% in all 35 points** (BF16 median 9.9%, max 13.7%; NVFP4 median 11.2%, max 16.5%), so no core was saturated on average. The measurement runs already requested 8 CPU cores (`cpu=8`; only the L4 smoke run had fewer). Caveat: psutil inside Modal's sandbox was not validated against a known load. GPU utilisation is lower for NVFP4 than for BF16 in **all 17 pairs of the main run** (e.g. A_c32 59% vs 77%, prefill C_c1 27% vs 61%, ShareGPT C=1 92% vs 97%): the faster format leaves the GPU idle more of the time, which points to non-GPU limits (scheduler, client, request gaps) taking a larger share. That compresses the ratio toward 1, so the measured ratios are more likely to understate the GPU-side gain than to inflate it; it cannot be quantified from this data. The single-stream points (C=1: GPU util 92-97%, busiest core 8%) are the least exposed.
- The H2d table in `REPORT.md` now reads GPU stats from the per-point raw JSON (rows of the resumed pass had none, hence the earlier `None` columns) and shows the busiest-core *mean*.
- NVFP4 is a **lower bound only if** the autotune would have found something; see Finding 2b (probably it would not).
- Each point is one run with 64-1000 prompts, no repeats, so no confidence intervals. The harness's own checks: no two identical numbers across precisions (`same_number_flags` empty), `kv_equal=False` as expected.

## Spend (Modal, winterge77 workspace)

| item | GPU | cost |
|---|---|---|
| stage 0 downloads | CPU | pennies |
| stage 1, three measured attempts + NVFP4 rerun | L4 | $0.046 + $0.060 + $0.162 + $0.112 = $0.38 |
| smoke run cancelled when the client went offline | L4 | $0.164 |
| smoke run preempted by Modal at ~18 min | L4 | ~$0.24 (estimate from 18 min x $0.8/h; no COST line was written) |
| final L4 smoke, complete | L4 | $0.245 |
| RTX PRO 6000, autotune on, 15 min limit | RTX PRO 6000 | $0.778 |
| RTX PRO 6000, autotune on, 60 min limit | RTX PRO 6000 | $3.053 |
| 12-03 autotune tests, all stopped early, no result (7 runs: $0.311, $2.041 (ran to its 40 min cap), $0.129, $0.194, $0.277, $0.324, $0.266) | RTX PRO 6000 | $3.54 |
| 12-03 stage 2, pass 1 (NVFP4 all, BF16 two points), autotune skipped | RTX PRO 6000 | $2.021 |
| 12-03 stage 2, pass 2 (BF16 rest, resumed) | RTX PRO 6000 | $2.020 |
| 12-03 debug-log run for the autotuner (inconclusive) | RTX PRO 6000 | $0.273 |
| 12-03 completion run `1203_135000_rep` (B_isl8000 both precisions + repeats) | RTX PRO 6000 | $1.590 |
| 12-03 load run `1203_150545_load` (ShareGPT C=64/128/256, 2 repeats per precision) | RTX PRO 6000 | $1.769 |
| **total, measured or estimated** | | **~$16.2** |
| one hung L4 run early on, billing not visible to me | L4 | up to $0.64 (upper bound) |

## Next steps (not run)

1. Settle why the fp4_gemm autotune stores nothing on sm_120: one more debug run, about $0.3, now that the server log is kept (Finding 2b). Only matters if a tuned NVFP4 number is wanted.
2. More repeats: A_c1 has n=2 (it is slow), the other anchors n=3; no confidence intervals yet.
3. B200: not run. Use the `rtx6000_tune`-style probe (`NVFP4_PROFILE=rtx6000_tune`, `NVFP4_TUNE_MIN=<minutes>`) first to see whether winners appear before paying for the full grid. Total spend is already ~$16.2, above the $15 hard cap in the task file (the cap was exceeded by the user-approved load run), so B200 needs an explicit decision.
