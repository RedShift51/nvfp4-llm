# NVFP4 vs BF16: `rtx6000_rep` run `1203_135000`

- GPU: `NVIDIA RTX PRO 6000 Blackwell Server Edition`, capability `(12, 0)`, torch `2.14.0+cu130 cuda 13.0`, Version: 0.34.0
- stack: `compressed-tensors                       0.17.0; flashinfer-jit-cache                     0.7.3+cu130; flashinfer-jit-cache-sm100a              0.7.3+cu130; flashinfer-jit-cache-sm103a              0.7.3+cu130; flashinfer-jit-cache-sm120f              0.7.3+cu130; flashinfer-jit-cache-sm80                0.7.3+cu130; flashinfer-jit-cache-sm89                0.7.3+cu130; flashinfer-jit-cache-sm90a               0.7.3+cu130; flashinfer-python                        0.7.3; nvidia-cutlass-dsl                       4.8.0; nvidia-cutlass-dsl-libs-base             4.8.0; nvidia-cutlass-dsl-libs-core             4.8.0; nvidia-cutlass-dsl-libs-cu12             4.8.0; nvidia-cutlass-dsl-libs-cu13             4.8.0; transformers                             5.22.2`
- **фактически потрачено: 1888 GPU-секунд (RTX_PRO_6000) = $1.590**  (restarts: 0, truncated: False)

## FP4 gate

- FP4 kernels confirmed in the NVFP4 profile: **True** (required on this GPU: True)
- `nvfp4`: marlin fallback `False`, FP4-kernel share `0.892`, Marlin share `-`; sanity answer: _The capital of France is Paris._
    - 85.4%  `_ZN7cutlass13device_kernelINS_4gemm6kernel13GemmUniversalIN4cute5tupleIJiiiiEEENS1_10colle`
    - 4.4%  `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv`
    - 2.3%  `void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, fals`
    - 1.5%  `void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false`
    - 1.3%  `void vllm::cvt_fp16_to_fp4<__nv_bfloat16, false, false>(int, int, int, int, __nv_bfloat16 `
- `bf16`: marlin fallback `False`, FP4-kernel share `-`, Marlin share `-`; sanity answer: _The capital of France is Paris._
    - 84.1%  `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv`
    - 7.7%  `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8`
    - 2.3%  `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv`
    - 1.3%  `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_64x4_tn_align8>`
    - 1.2%  `void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, fals`

## KV capacity

| precision | KV tokens | max concurrency at 8192 |
|---|---|---|
| nvfp4 | 236544 | 28.88 |
| bf16 | 67584 | 8.25 |

## Throughput, NVFP4 / BF16 on the same shape

| point | BF16 tok/s | NVFP4 tok/s | **ratio** | TTFT mean BF16/NVFP4 ms | TTFT p99 BF16/NVFP4 ms | TPOT BF16/NVFP4 ms |
|---|---|---|---|---|---|---|
| A_c1_r2 | 21.1 | 41.3 | **1.95** | 141.8/91.7 | 206.5/94.8 | 46.92/23.92 |
| B_isl8000 | 51.6 | 138.5 | **2.68** | 49612.8/8971.6 | 70768.1/23015.8 | 128.31/148.95 |
| C_c1_r2 | 1.3 | 3.1 | **2.44** | 792.5/324.0 | 797.8/330.4 | -/- |
| C_c1_r3 | 1.3 | 3.8 | **3.00** | 793.0/264.1 | 799.2/269.6 | -/- |
| sharegpt_c32_r2 | 481.9 | 1015.7 | **2.11** | 346.4/95.8 | 1461.3/145.5 | 54.15/25.77 |
| sharegpt_c32_r3 | 489.5 | 1050.4 | **2.15** | 197.1/85.4 | 299.8/143.4 | 53.72/24.76 |

## Is the GPU the bottleneck? (H2d)

`busiest core mean` is the mean over the run of the busiest CPU core (the honest number); `busiest core peak` is a single-sample maximum (usually one spike at the start of a bench) and says little. GPU stats are read from the per-point raw JSON when the summary row lacks them (rows of a resumed pass carry none).

| run | GPU util % | running max | waiting max | busiest core mean % | busiest core peak % | min SM clock MHz |
|---|---|---|---|---|---|---|
| bf16_A_c1_r2 (bf16) | 97 | 1.0 | 0.0 | 7.9 | 100 | 2302 |
| bf16_B_isl8000 (bf16) | 91 | 8.0 | 28.0 | 8.3 | 100 | 2212 |
| bf16_C_c1_r2 (bf16) | 58 | 0.0 | 0.0 | 12.1 | 100 | 2257 |
| bf16_C_c1_r3 (bf16) | 56 | 0.0 | 0.0 | 11.6 | 100 | 2265 |
| bf16_sharegpt_c32_r2 (bf16) | 87 | 32.0 | 0.0 | 8.9 | 100 | 2242 |
| bf16_sharegpt_c32_r3 (bf16) | 87 | 32.0 | 0.0 | 8.5 | 100 | 2287 |
| nvfp4_A_c1_r2 (nvfp4) | 94 | 1.0 | 0.0 | 8.3 | 28 | 2295 |
| nvfp4_B_isl8000 (nvfp4) | 79 | 29.0 | 24.0 | 9.6 | 100 | 2265 |
| nvfp4_C_c1_r2 (nvfp4) | 38 | 0.0 | 0.0 | 12.6 | 100 | 2302 |
| nvfp4_C_c1_r3 (nvfp4) | 30 | 0.0 | 0.0 | 16.0 | 100 | 2302 |
| nvfp4_sharegpt_c32_r2 (nvfp4) | 78 | 32.0 | 0.0 | 9.8 | 24 | 2295 |
| nvfp4_sharegpt_c32_r3 (nvfp4) | 76 | 32.0 | 0.0 | 10.5 | 100 | 2287 |

## Amdahl ceiling

- linear (GEMM) share of BF16 kernel time p = **0.963**; ceiling with weights 3.56x smaller: **3.25x**; ceiling with infinitely fast linears: 26.78x
- kernel-time ratio BF16/NVFP4 (one request, batch 1): 1.91x; observed end-to-end at A_c1: -x

## Detectors

- same-number flags: `[]`; equal KV capacity flag: `False`; flags dropped from `vllm serve`: `[]`

## Deviations from the task file

- slice B top point uses ISL=8000, not 8192: --max-model-len is 8192 and OSL=128 must fit
- number of prompts grows with concurrency (8*C, min 40, max 1000) instead of 1000 everywhere: 1000 prompts at C=1 is hours
- one server per precision: the kernel profile (gate, categories, Amdahl) is taken with CUDA graphs ON, batch 1, instead of a separate --enforce-eager server (saves 2 server starts)
- FP8 skipped in the first round (as the task file says)
