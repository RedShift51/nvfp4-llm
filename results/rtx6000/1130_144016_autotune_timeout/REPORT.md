# NVFP4 vs BF16: `rtx6000` run `1130_144016`

- GPU: `NVIDIA RTX PRO 6000 Blackwell Server Edition`, capability `(12, 0)`, torch `2.14.0+cu130 cuda 13.0`, Version: 0.34.0
- stack: `compressed-tensors                       0.17.0; flashinfer-jit-cache                     0.7.3+cu130; flashinfer-jit-cache-sm100a              0.7.3+cu130; flashinfer-jit-cache-sm103a              0.7.3+cu130; flashinfer-jit-cache-sm120f              0.7.3+cu130; flashinfer-jit-cache-sm80                0.7.3+cu130; flashinfer-jit-cache-sm89                0.7.3+cu130; flashinfer-jit-cache-sm90a               0.7.3+cu130; flashinfer-python                        0.7.3; nvidia-cutlass-dsl                       4.8.0; nvidia-cutlass-dsl-libs-base             4.8.0; nvidia-cutlass-dsl-libs-core             4.8.0; nvidia-cutlass-dsl-libs-cu12             4.8.0; nvidia-cutlass-dsl-libs-cu13             4.8.0; transformers                             5.22.2`
- **фактически потрачено: 3626 GPU-секунд (RTX_PRO_6000) = $3.053**  (restarts: 0, truncated: True)
- **run stopped with an error:** `[AutoTuner]: Tuning fp4_gemm:  95%|█████████▌| 20/21 [02:08<00:06,  6.55s/profile]`

## FP4 gate

- FP4 kernels confirmed in the NVFP4 profile: **None** (required on this GPU: None)

## KV capacity

| precision | KV tokens | max concurrency at 8192 |
|---|---|---|

## Throughput, NVFP4 / BF16 on the same shape

| point | BF16 tok/s | NVFP4 tok/s | **ratio** | TTFT mean BF16/NVFP4 ms | TTFT p99 BF16/NVFP4 ms | TPOT BF16/NVFP4 ms |
|---|---|---|---|---|---|---|

## Is the GPU the bottleneck? (H2d)

| run | GPU util % | running max | waiting max | busiest CPU core % | min SM clock MHz |
|---|---|---|---|---|---|

## Amdahl ceiling

- linear (GEMM) share of BF16 kernel time p = **-**; ceiling with weights -x smaller: **-x**; ceiling with infinitely fast linears: -x
- kernel-time ratio BF16/NVFP4 (one request, batch 1): -x; observed end-to-end at A_c1: -x

## Detectors

- same-number flags: `[]`; equal KV capacity flag: `False`; flags dropped from `vllm serve`: `None`

## Deviations from the task file

- slice B top point uses ISL=8000, not 8192: --max-model-len is 8192 and OSL=128 must fit
- number of prompts grows with concurrency (8*C, min 40, max 1000) instead of 1000 everywhere: 1000 prompts at C=1 is hours
- one server per precision: the kernel profile (gate, categories, Amdahl) is taken with CUDA graphs ON, batch 1, instead of a separate --enforce-eager server (saves 2 server starts)
- FP8 skipped in the first round (as the task file says)
