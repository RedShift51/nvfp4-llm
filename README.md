# nvfp4-llm: a reproducible harness for measuring NVFP4 on different Blackwells

What does NVFP4 really give for LLM serving on a datacenter Blackwell (B200, sm_100) compared with workstation Blackwell
(RTX PRO 6000, sm_120)? vLLM takes different code paths on the two (`is_device_capability_family(100)` vs `(120)`), so a number
from one does not transfer to the other. This repo is the harness to measure it the same way on any card, plus the numbers.

Model pair: `Qwen/Qwen3-32B` (BF16) vs `RedHatAI/Qwen3-32B-NVFP4`, vLLM 0.34.0, one GPU, no tensor parallel.
The experiment definition (questions, hypotheses H2a-H2d, stage plan) is in [docs/TASK.md](docs/TASK.md) (Russian).

## Status

| stage | card | state |
|---|---|---|
| 0 weights into a Modal Volume | CPU | done |
| 1 plumbing, Qwen3-0.6B | L4 (sm_89) | **done**, see `results/l4_smoke/` |
| 2 harness validation against the published 1.9-2.1x | RTX PRO 6000 (sm_120) | **done** (`results/rtx6000/1203_112853/` + completion run `results/rtx6000/1203_135000_rep/`): all 18 points for both precisions; decode ratios 1.90-2.16x = the published range; repeats agree to 1-2% on throughput. `fp4_gemm` autotune skipped, see [docs/FINDINGS.md](docs/FINDINGS.md) |
| 3 clean pass | B200 (sm_100) | not run yet |

**RTX PRO 6000 result (Qwen3-32B, vLLM 0.34.0, one card, run `1203_112853`, full tables in [results/rtx6000/1203_112853/REPORT.md](results/rtx6000/1203_112853/REPORT.md)):**

| shape | NVFP4/BF16 tok/s |
|---|---|
| ShareGPT C=1 / 8 / 32 / 64 / 128 / 256 | 1.93 / 1.90 / 2.07 / 2.10 / 1.95 / 2.01 |
| prefill-only (ISL 4096, OSL 1) C=1 / 8 / 32 | 2.99 / 2.82 / 2.76 |
| points where BF16 queues (its KV cache is 3.5x smaller), incl. ISL=8000 | 2.64-3.28 (memory effect on top of speed) |

Under load (ShareGPT C=256, `results/rtx6000/1203_150545_load/`): BF16 mean TTFT 8.5-8.6 s in 3/3 runs, NVFP4 0.4-0.8 s (mean ratio 11-21x, unstable), **median TTFT ratio ~30x, stable**; at C=64/128 the TTFT gap is only 2-3x. Caveats: n = 1 per point except anchors repeated 2-3 times (throughput spread 0.2-2%, TTFT much noisier, no confidence intervals); FlashInfer `fp4_gemm` autotune was skipped because on sm_120 it
produced no winners (Finding 2b), so NVFP4 ran with FlashInfer's default tactics.

**There are no B200 numbers in this repo yet.** The only numbers here are from an L4, which has no FP4 tensor cores: vLLM runs
NVFP4 there as weight-only FP4 through the Marlin kernel, and the harness's FP4 gate correctly reports that. They prove the
plumbing, they say nothing about Blackwell. L4 run `1130_134557` (Qwen3-0.6B, 32 prompts per point, so each point is noisy):

| point | BF16 tok/s | NVFP4 tok/s | ratio |
|---|---|---|---|
| ShareGPT C=1 | 161 | 246 | 1.53 |
| ShareGPT C=8 | 767 | 1076 | 1.40 |
| ShareGPT C=32 | 1157 | 1619 | 1.40 |

Full tables (TTFT/TPOT, H2d, Amdahl) in [results/l4_smoke/1130_134557/REPORT.md](results/l4_smoke/1130_134557/REPORT.md),
raw per-run JSON and the run log next to it. The L4 stage cost about $0.25 for the final run, about $1 in total including debugging.

## Findings and spend

[docs/FINDINGS.md](docs/FINDINGS.md) has the bugs found and fixed, the cold-autotune finding (on RTX PRO 6000 the FP4 GEMM autotune yields no winners, so a cold start never finishes; ~$7.7 went into finding that out), the stage 2 result and the spend log (~$16.2 total so far).

## Run it

```
pip install modal && modal setup
modal run nvfp4/stage0_download.py --which all                  # weights + ShareGPT into a Volume (CPU container)
NVFP4_PROFILE=l4_smoke modal run --detach nvfp4/bench_main.py   # ~$0.25, verifies the whole path
NVFP4_PROFILE=rtx6000  modal run --detach nvfp4/bench_main.py   # ~$2 per pass; 40 min cap, BF16 may need a second pass:
NVFP4_RESUME_RUN=<run id> NVFP4_PROFILE=rtx6000 modal run --detach nvfp4/bench_main.py   # continues that run folder, fresh budget
NVFP4_PROFILE=b200     modal run --detach nvfp4/bench_main.py   # ~$5
python nvfp4/make_report.py results/<profile>/<run>/<profile>_summary.json > REPORT.md
sh nvfp4/watch.sh rtx6000     # live view of a running job: container, sidecar log, vLLM server log tail (read-only, free)
```

The run is `spawn()`ed: it lives on Modal's side and survives your laptop going offline. Progress goes to a sidecar log on the
results Volume (`debug_<profile>.log`, pushed every 20 s); each measurement is its own JSON the moment it finishes. A preempted
run restarts by itself and resumes from the finished points (cumulative budget is enforced across restarts).
To add another card, add a profile to `PROFILES` in `nvfp4/bench_main.py` (GPU name, expected compute capability, models, grid).

## What the harness protects against

A silent "NVFP4" that is not FP4 is the most likely way to publish a wrong number, so the harness fails loudly:

- compute-capability assertion per profile (wrong GPU stops the run before any spend);
- FP4 gate: torch-profiler kernel names must contain FP4 kernels and no Marlin fallback on Blackwell, otherwise the run stops (this is a result in itself);
- the startup log must name the expected quantization scheme; a meaningful `temperature=0` answer is required from every precision;
- before each server start the port and GPU memory must be free, and before each bench the served model path is checked (a leftover server once made an "NVFP4" run measure BF16);
- identical server flags for all precisions, dropped flags recorded; `--ignore-eos` and an output-token check for synthetic shapes;
- same-number detector (two configs within 0.5% on the same shape), equal-KV-capacity detector, failed requests invalidate a point;
- H2d diagnostics per point: GPU utilization, running/waiting requests from vLLM metrics, busiest CPU core, minimum SM clock;
- Amdahl ceiling from the kernel profile; an observed speedup above the ceiling is flagged as a measurement error.

## Known deviations from the task file

- prompts per point grow with concurrency (8*C, 40..1000) instead of 1000 everywhere: 1000 prompts at C=1 on a 32B model takes hours;
- slice B's top point uses ISL=8000, not 8192 (`--max-model-len 8192` must also fit OSL=128);
- one server per precision, so the kernel profile is taken with CUDA graphs on at batch 1, not on a separate `--enforce-eager` server; the torch profiler is configured on that server but idle during measurement. Its overhead on throughput has not been measured separately yet;
- FP8 is skipped in the first round, as in the task file.
