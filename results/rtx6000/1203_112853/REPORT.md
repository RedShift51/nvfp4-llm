# NVFP4 vs BF16: `rtx6000` run `1203_112853`

- GPU: `NVIDIA RTX PRO 6000 Blackwell Server Edition`, capability `(12, 0)`, torch `2.14.0+cu130 cuda 13.0`, Version: 0.34.0
- stack: `compressed-tensors                       0.17.0; flashinfer-jit-cache                     0.7.3+cu130; flashinfer-jit-cache-sm100a              0.7.3+cu130; flashinfer-jit-cache-sm103a              0.7.3+cu130; flashinfer-jit-cache-sm120f              0.7.3+cu130; flashinfer-jit-cache-sm80                0.7.3+cu130; flashinfer-jit-cache-sm89                0.7.3+cu130; flashinfer-jit-cache-sm90a               0.7.3+cu130; flashinfer-python                        0.7.3; nvidia-cutlass-dsl                       4.8.0; nvidia-cutlass-dsl-libs-base             4.8.0; nvidia-cutlass-dsl-libs-core             4.8.0; nvidia-cutlass-dsl-libs-cu12             4.8.0; nvidia-cutlass-dsl-libs-cu13             4.8.0; transformers                             5.22.2`
- **фактически потрачено: 2399 GPU-секунд (RTX_PRO_6000) = $2.020**  (restarts: 1, truncated: True)
- **run stopped with an error:** `RuntimeError: bench hung > 81.893235206604s, killed: vllm bench serve --backend openai-chat --base-url http://localhost:8000 --endpoint /v1/chat/completions --model m --tokenizer /weights/hf/Qwen/Qwen`

## FP4 gate

- FP4 kernels confirmed in the NVFP4 profile: **True** (required on this GPU: True)
- `nvfp4`: marlin fallback `False`, FP4-kernel share `0.893`, Marlin share `-`; sanity answer: _The capital of France is Paris._
    - 85.3%  `_ZN7cutlass13device_kernelINS_4gemm6kernel13GemmUniversalIN4cute5tupleIJiiiiEEENS1_10colle`
    - 4.4%  `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv`
    - 2.2%  `void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, fals`
    - 1.5%  `void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false`
    - 1.3%  `void vllm::cvt_fp16_to_fp4<__nv_bfloat16, false, false>(int, int, int, int, __nv_bfloat16 `
- `bf16`: marlin fallback `False`, FP4-kernel share `-`, Marlin share `-`; sanity answer: _The capital of France is Paris._
    - 84.2%  `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv`
    - 7.6%  `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8`
    - 2.3%  `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv`
    - 1.3%  `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_64x4_tn_align8>`
    - 1.1%  `void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, fals`

## KV capacity

| precision | KV tokens | max concurrency at 8192 |
|---|---|---|
| nvfp4 | 236544 | 28.88 |
| bf16 | 67584 | 8.25 |

## Throughput, NVFP4 / BF16 on the same shape

| point | BF16 tok/s | NVFP4 tok/s | **ratio** | TTFT mean BF16/NVFP4 ms | TTFT p99 BF16/NVFP4 ms | TPOT BF16/NVFP4 ms |
|---|---|---|---|---|---|---|
| A_c1 | 21.0 | 40.8 | **1.94** | 206.6/91.9 | 208.6/99.4 | 46.96/24.27 |
| A_c128 | 501.8 | 1562.2 | **3.11** | 30394.0/3207.2 | 59186.0/9025.7 | 94.30/69.16 |
| A_c32 | 440.0 | 848.2 | **1.93** | 2886.0/1281.8 | 5656.6/2148.6 | 61.50/32.72 |
| A_c64 | 459.1 | 1476.1 | **3.22** | 6956.8/1567.6 | 26582.1/4188.6 | 92.03/37.17 |
| A_c8 | 149.8 | 306.2 | **2.04** | 1136.7/115.3 | 1492.4/274.4 | 49.11/25.76 |
| B_isl2048 | 206.2 | 675.3 | **3.28** | 5171.1/733.9 | 11308.1/1634.3 | 93.20/41.71 |
| B_isl4096 | 98.5 | 259.9 | **2.64** | 20439.5/3830.9 | 32878.0/10167.3 | 119.30/92.94 |
| B_isl512 | 430.7 | 930.7 | **2.16** | 2198.3/793.7 | 2975.5/1098.2 | 57.29/28.25 |
| C_c1 | 1.3 | 3.7 | **2.99** | 796.7/266.7 | 800.0/274.9 | -/- |
| C_c32 | 1.3 | 3.6 | **2.76** | 20967.3/7463.0 | 25989.3/9581.5 | -/- |
| C_c8 | 1.3 | 3.7 | **2.82** | 5501.7/1932.0 | 7380.0/2676.4 | -/- |
| sharegpt_c1 | 21.3 | 41.1 | **1.93** | 82.8/42.6 | 163.4/75.9 | 46.88/24.14 |
| sharegpt_c128 | 1203.3 | 2345.5 | **1.95** | 742.0/321.7 | 5517.5/2090.2 | 96.79/49.81 |
| sharegpt_c256 | 1286.9 | 2580.6 | **2.01** | 8607.1/656.8 | 18868.1/2050.6 | 160.91/86.93 |
| sharegpt_c32 | 489.0 | 1011.2 | **2.07** | 198.5/134.0 | 301.5/552.8 | 53.76/26.02 |
| sharegpt_c64 | 818.3 | 1714.9 | **2.10** | 474.1/151.0 | 2878.8/591.8 | 65.91/31.06 |
| sharegpt_c8 | 141.5 | 269.0 | **1.90** | 152.3/76.4 | 269.6/117.1 | 46.88/24.63 |

## Is the GPU the bottleneck? (H2d)

`busiest core mean` is the mean over the run of the busiest CPU core (the honest number); `busiest core peak` is a single-sample maximum (usually one spike at the start of a bench) and says little. GPU stats are read from the per-point raw JSON when the summary row lacks them (rows of a resumed pass carry none).

| run | GPU util % | running max | waiting max | busiest core mean % | busiest core peak % | min SM clock MHz |
|---|---|---|---|---|---|---|
| bf16_A_c1 (bf16) | 97 | 1.0 | 0.0 | 8.4 | 100 | 2325 |
| bf16_A_c128 (bf16) | 90 | 62.0 | 103.0 | 8.9 | 100 | 2190 |
| bf16_A_c32 (bf16) | 77 | 32.0 | 14.0 | 11.2 | 100 | 2205 |
| bf16_A_c64 (bf16) | 85 | 62.0 | 55.0 | 9.9 | 100 | 2197 |
| bf16_A_c8 (bf16) | 80 | 8.0 | 0.0 | 9.9 | 100 | 2235 |
| bf16_B_isl2048 (bf16) | 75 | 31.0 | 23.0 | 11.1 | 100 | 2205 |
| bf16_B_isl4096 (bf16) | 88 | 16.0 | 27.0 | 8.8 | 27 | 2190 |
| bf16_B_isl512 (bf16) | 57 | 32.0 | 2.0 | 11.5 | 100 | 2175 |
| bf16_C_c1 (bf16) | 61 | 0.0 | 0.0 | 10.8 | 33 | 2235 |
| bf16_C_c32 (bf16) | 84 | 3.0 | 28.0 | 10.7 | 100 | 2167 |
| bf16_C_c8 (bf16) | 65 | 3.0 | 3.0 | 13.7 | 100 | 2205 |
| bf16_sharegpt_c1 (bf16) | 97 | 1.0 | 0.0 | 8.2 | 28 | 2190 |
| bf16_sharegpt_c128 (bf16) | 92 | 128.0 | 31.0 | 9.5 | 100 | 2220 |
| bf16_sharegpt_c256 (bf16) | 91 | 256.0 | 153.0 | 9.3 | 50 | 2212 |
| bf16_sharegpt_c32 (bf16) | 87 | 32.0 | 0.0 | 8.1 | 31 | 2310 |
| bf16_sharegpt_c64 (bf16) | 90 | 64.0 | 2.0 | 10.0 | 100 | 2205 |
| bf16_sharegpt_c8 (bf16) | 87 | 8.0 | 0.0 | 8.5 | 100 | 2377 |
| nvfp4_A_c1 (nvfp4) | 94 | 1.0 | 0.0 | 8.8 | 100 | 2325 |
| nvfp4_A_c128 (nvfp4) | 71 | 128.0 | 99.0 | 11.2 | 100 | 2325 |
| nvfp4_A_c32 (nvfp4) | 59 | 32.0 | 15.0 | 11.5 | 100 | 2272 |
| nvfp4_A_c64 (nvfp4) | 59 | 64.0 | 39.0 | 11.5 | 100 | 2310 |
| nvfp4_A_c8 (nvfp4) | 67 | 8.0 | 0.0 | 8.5 | 27 | 2310 |
| nvfp4_B_isl2048 (nvfp4) | 48 | 32.0 | 0.0 | 14.3 | 100 | 2295 |
| nvfp4_B_isl4096 (nvfp4) | 68 | 32.0 | 25.0 | 11.7 | 100 | 2310 |
| nvfp4_B_isl512 (nvfp4) | 41 | 32.0 | 0.0 | 14.8 | 100 | 2310 |
| nvfp4_B_isl8000 (nvfp4) | 80 | 29.0 | 24.0 | 10.2 | 100 | 2265 |
| nvfp4_C_c1 (nvfp4) | 27 | 0.0 | 0.0 | 16.5 | 100 | 2317 |
| nvfp4_C_c32 (nvfp4) | 63 | 4.0 | 25.0 | 11.9 | 100 | 2295 |
| nvfp4_C_c8 (nvfp4) | 32 | 4.0 | 4.0 | 11.3 | 25 | 2317 |
| nvfp4_sharegpt_c1 (nvfp4) | 92 | 1.0 | 0.0 | 8.4 | 100 | 2317 |
| nvfp4_sharegpt_c128 (nvfp4) | 82 | 128.0 | 50.0 | 10.7 | 100 | 2325 |
| nvfp4_sharegpt_c256 (nvfp4) | 82 | 256.0 | 93.0 | 10.1 | 29 | 2287 |
| nvfp4_sharegpt_c32 (nvfp4) | 77 | 32.0 | 0.0 | 11.2 | 100 | 2310 |
| nvfp4_sharegpt_c64 (nvfp4) | 79 | 64.0 | 0.0 | 8.8 | 50 | 2287 |
| nvfp4_sharegpt_c8 (nvfp4) | 75 | 8.0 | 0.0 | 10.8 | 100 | 2325 |

## Amdahl ceiling

- linear (GEMM) share of BF16 kernel time p = **0.964**; ceiling with weights 3.56x smaller: **3.25x**; ceiling with infinitely fast linears: 27.44x
- kernel-time ratio BF16/NVFP4 (one request, batch 1): 1.91x; observed end-to-end at A_c1: 1.94x

## Detectors

- same-number flags: `[]`; equal KV capacity flag: `False`; flags dropped from `vllm serve`: `[]`

## Deviations from the task file

- slice B top point uses ISL=8000, not 8192: --max-model-len is 8192 and OSL=128 must fit
- number of prompts grows with concurrency (8*C, min 40, max 1000) instead of 1000 everywhere: 1000 prompts at C=1 is hours
- one server per precision: the kernel profile (gate, categories, Amdahl) is taken with CUDA graphs ON, batch 1, instead of a separate --enforce-eager server (saves 2 server starts)
- FP8 skipped in the first round (as the task file says)
