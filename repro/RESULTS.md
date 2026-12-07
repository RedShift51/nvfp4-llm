# fp4_gemm autotune on sm_120: standalone repro log (2026-12-07)

Goal: check outside vLLM, with stock FlashInfer and no custom hook, whether the autotuner stores winners for `mm_fp4` on RTX PRO 6000 (sm_120).
Hardware for all runs: Modal RTX PRO 6000 Blackwell Server Edition, capability (12, 0), driver 620.70.06, torch 2.15.0+cu132 (pip), nvcc 13.5.
Script: `repro_fp4_autotune.py` (standalone). Launcher: `repro_modal.py` (spawn, hard timeouts). Raw logs: `../results/repro/<run_id>/fi_<ver>/*.log`, launcher logs `logs/`.

## Runs

| run id | image | what | result | cost (est., s x $0.000842) |
|---|---|---|---|---|
| 1207_repro | pip torch + flashinfer-python + jit-cache, pip nvcc **not on PATH** | 4 shapes x {cutlass, cutlass+DISABLE_STREAM_K=1, auto}, FI 0.7.3 and 0.7.6.post1 | all rc=0; after every autotuned call `dirty=False cache=0 winners=0`; log says `Skipped 32 unsupported tactic(s)` per profile (16 with the flag on 0.7.6.post1; flag does nothing on 0.7.3; `auto` skips 48-56) | $0.102 (71 s + 50 s) |
| 1207_dbg | same | debug logging via `FLASHINFER_LOGGING_LEVEL=debug` | **all 992 tactics raise** `Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist` | $0.033 |
| 1207_nvcc | + nvcc symlinked to /usr/local/cuda/bin, `CUDA_HOME` set | full set again | state still `cache=0 winners=0`; **all 992 tactics raise `Ninja build failed`**: `fatal error: cuda_runtime.h / cuda_fp16.h / cuda_runtime_api.h: No such file or directory` while JIT-building `trtllm_utils`. Hit the time caps (542 s and 560 s: `4_backend_auto` skipped on 0.7.6.post1, the third step timed out on 0.7.3) | $0.928 |

Total this session: about $1.06 (estimate from function seconds; Modal billing is the authority). I had estimated $0.3-0.6; the overrun is run 1207_nvcc, where JIT builds now ran until the caps.

| 1207_devel | `nvidia/cuda:13.5.0-devel-ubuntu24.04` (full toolkit + headers), FI 0.7.6.post1, `FLASHINFER_LOGGING_LEVEL=debug` | 4 shapes, cutlass | **works**: `dirty=True`, winners 1 -> 5 -> 9 -> 25, 0 tactic failures, cos ~0.991 | $0.020 (24 s) |
| 1207_devel_old | same image, FI 0.7.3 | same | **works**: winners 1 -> 5 -> 9 -> 25, 0 failures | $0.021 (25 s) |

Total this session ~$1.10 (estimate from function seconds).

## UPDATE: conclusion after the valid-environment runs

In a correctly built environment (CUDA 13.5 devel image: nvcc + headers) stock FlashInfer **0.7.3 and 0.7.6.post1 both store winners for fp4_gemm on sm_120**. So the `cache=0 winners=0` seen earlier is **not a FlashInfer sm_120 bug**; it appears when every tactic raises during profiling, which in my broken repro images was caused by a missing nvcc / missing CUDA headers. The earlier vLLM image symlinked a pip nvcc to /usr/local/cuda/bin and set CUDA_HOME but had no `/usr/local/cuda/include`, which is the same shape as the failing repro image 1207_nvcc. **Hypothesis, not proven**: the vLLM exception text was never seen (logger level bug). Verifying it needs one vLLM-image run with `FLASHINFER_LOGGING_LEVEL=debug` (~$0.3) or a check of the vLLM image for `/usr/local/cuda/include/cuda_runtime.h` (cheap, a few cents).

Consequence for the brief: there is **no bug to report** and no sm_120 data point to add that contradicts RFC #3920. The only supported, neutral observation is the silent-failure one (every tactic raising -> empty cache, no error, cause only at DEBUG via `FLASHINFER_LOGGING_LEVEL`). Do not post it as an sm_120 bug.

## What is established

1. In this image every tactic raises during profiling, so the autotuner has no valid candidate and ends with `cache=0 winners=0` **without any error**. At INFO level the only trace is `Skipped N unsupported tactic(s) ... (enable debug logs to see details)`; the exception text is only logged at DEBUG.
2. In this image the cause is an **environment defect of my image** (first: no nvcc; then: no CUDA headers). It is not shown to be a FlashInfer bug, and it says nothing about the earlier vLLM run, whose image had a nvcc symlink and CUDA_HOME.
3. The log line counts match the tactic list: 32 offered / 32 skipped by default; with `FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1` on 0.7.6.post1: 16 / 16 (PR #7819 describes 8 tiles x 4 configs = 32, 16 data-parallel).
4. `logging.getLogger("flashinfer.jit")` does **not** reach FlashInfer's logger: `FlashInferJITLogger("flashinfer.jit")` is instantiated directly and not registered with `logging`. The level comes from `FLASHINFER_LOGGING_LEVEL`. Our earlier vLLM debug-log run (`fi_persist_hook.py`, FI_DEBUG) used `getLogger`, which is the likely reason it was "inconclusive" (0 failure lines). Not yet proven for the vLLM image.

## Not established

- Whether the earlier vLLM/sm_120 `winners=0` had the same cause (tactics raising) or another. Needs the real exception text from the vLLM image (set `FLASHINFER_LOGGING_LEVEL=debug`).
- Anything about sm_100/B200 (never run).
- Any with/without-autotuning performance difference on sm_120 (never measured).
- Whether FlashInfer 0.7.6.post1 fixes the vLLM-run behaviour (the repro does not run in a valid environment yet).

## Do NOT post anything yet

No GitHub comment or issue is justified by these data. Candidate neutral RFC #3920 observation that *is* supported: "when every tactic raises during profiling, the autotuner finishes with an empty cache and no error; the cause is only visible at DEBUG, via `FLASHINFER_LOGGING_LEVEL` (not `logging.getLogger`)". This is a silent-failure observation, not an sm_120 bug, and needs a validly built environment to be worth posting.

## Next step (optional, needs a go)

Check the vLLM image: does `/usr/local/cuda/include/cuda_runtime.h` exist, and what does the debug log of the real fp4_gemm autotune say with `FLASHINFER_LOGGING_LEVEL=debug`. If headers are missing, the stage-2 `fp4_gemm autotune skipped` decision was right for the wrong reason and a tuned NVFP4 number may be obtainable by fixing the image.
