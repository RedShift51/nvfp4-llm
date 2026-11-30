# Findings and spend log (2026-11-30)

Everything below is from the run logs in `results/`; where something is an estimate or a guess it says so.

## State

- Stage 0 (weights into a Modal Volume, CPU): done.
- Stage 1 (L4, Qwen3-0.6B plumbing): done, the full harness path works (`results/l4_smoke/1130_134557/`).
- Stage 2 (RTX PRO 6000, Qwen3-32B): **no measurements yet.** Two attempts ended with the NVFP4 server not becoming ready (see below).
- Stage 3 (B200): not run. Not required for the main result: a 32B NVFP4 model (~21 GB) fits one RTX PRO 6000 (96 GB), which is the cheaper and more common serving card for it.

## Finding 1: cold FlashInfer fp4_gemm autotune does not finish in an hour on RTX PRO 6000

vLLM 0.34.0 + FlashInfer 0.7.3, Qwen3-32B-NVFP4, one RTX PRO 6000 Blackwell Server Edition (sm_120), CUDA graphs on, default settings.

- During server startup vLLM tunes the FP4 GEMM (`[AutoTuner]: Tuning fp4_gemm`). One pass = 21 profiles x ~6.4 s = ~2 min 10 s.
- Run `1130_141323` (autotune on, 15 min wait limit): server not ready after 15 min. Cost $0.778.
- Run `1130_144016` (autotune on, 60 min wait limit): ~27 passes in 3572 s, still tuning, stopped by the harness with `TimeoutError: server not ready`. Cost $3.053. No measurements. Logs: `results/rtx6000/1130_144016_autotune_timeout/run.log`.
- The tuning result is written to disk only when tuning completes (`/cache/flashinfer_autotune` stayed empty for the whole hour, checked inside the container), so a stop loses all of it.
- The number of unique FP4 GEMM shapes in this model is about 4 (qkv, o_proj, gate_up, down), so ~27 passes is far more than expected. Hypothesis (**not verified**): results are not reused across the 64 layers. Not investigated further because of cost.
- Relevant vLLM knobs found in `vllm/envs.py`: `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR`, `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS` (e.g. `fp4_gemm`).
- Consequence for the measurement: running with autotune skipped gives a **lower bound** for NVFP4 (default tactic instead of a tuned one); BF16 has no such step.

## Finding 2: bugs that would have silently corrupted or wasted the B200 run (all found on L4, all fixed)

1. The slim image has no `pkill` (`/bin/sh: pkill: not found`), so vLLM servers were never killed between precisions. The second server could not bind the port, and the harness measured the first server under the "NVFP4" label (BF16 and "NVFP4" differed by 0.6%, just above the 0.5% same-number detector). Fixed: kill via `psutil`, `procps` in the image, port/GPU-memory freed before the next server, served-model path checked before every server use and every bench.
2. The FP4-kernel regex matched `sm100`/`sm120`, so plain BF16 GEMMs (`nvjet_sm100_*`) would have been counted as FP4 and the gate would have passed on a fallback. Fixed to FP4-specific names only.
3. FlashInfer kernels were disabled in the image ("FlashInfer kernels are disabled: flashinfer-cubin is not installed ..."). Fixed with `flashinfer-jit-cache` (prebuilt for sm_89/sm_100a/sm_120f) + ninja + visible nvcc; the image build fails if `has_flashinfer()` is false.
4. An invalid bench (failed requests / wrong output length) was written to the same file that a restart treats as a finished point. Fixed: invalid results go to `*.json.invalid`.
5. vLLM 0.34 enables the torch profiler with `--profiler-config`, not `VLLM_TORCH_PROFILER_DIR`; `--disable-log-requests` no longer exists.
6. A `.remote()` call was cancelled when the client lost its connection, and a preempted container is restarted from scratch by Modal. Fixed: `spawn()` + resumable run folders (`results/<profile>_<run_id>/`) + cumulative budget across restarts.
7. Containers have little CPU by default and the busiest core hit 100% in most L4 runs (H2d check). Real profiles now request 8 cores.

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
| **total, measured or estimated** | | **~$4.9** |
| one hung L4 run early on, billing not visible to me | L4 | up to $0.64 (upper bound) |

## Next step (not run)

Run stage 2 with `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=fp4_gemm`: server starts in a few minutes, estimated $1.5-2 with a 40 minute cap. Check the ShareGPT ratio against the published RTX PRO 6000 result (NVFP4/BF16 = 1.9-2.1x at concurrency 8-64). Label every NVFP4 number as a lower bound. After that, decide about B200 (a cold autotune there would cost more, and its cache would not carry over from the RTX).
