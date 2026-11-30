# NVFP4 vs BF16: `l4_smoke` run `1130_134557`

- GPU: `NVIDIA L4`, capability `(8, 9)`, torch `2.14.0+cu130 cuda 13.0`, Version: 0.34.0
- stack: `compressed-tensors                       0.17.0; flashinfer-jit-cache                     0.7.3+cu130; flashinfer-jit-cache-sm100a              0.7.3+cu130; flashinfer-jit-cache-sm103a              0.7.3+cu130; flashinfer-jit-cache-sm120f              0.7.3+cu130; flashinfer-jit-cache-sm80                0.7.3+cu130; flashinfer-jit-cache-sm89                0.7.3+cu130; flashinfer-jit-cache-sm90a               0.7.3+cu130; flashinfer-python                        0.7.3; nvidia-cutlass-dsl                       4.8.0; nvidia-cutlass-dsl-libs-base             4.8.0; nvidia-cutlass-dsl-libs-core             4.8.0; nvidia-cutlass-dsl-libs-cu12             4.8.0; nvidia-cutlass-dsl-libs-cu13             4.8.0; transformers                             5.22.2`
- **фактически потрачено: 1104 GPU-секунд (L4) = $0.245**  (restarts: 0, truncated: False)

## FP4 gate

- FP4 kernels confirmed in the NVFP4 profile: **False** (required on this GPU: False)
- `nvfp4`: marlin fallback `True`, FP4-kernel share `-`, Marlin share `0.466`; sanity answer: _The capital of France is Paris._
    - 36.3%  `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv`
    - 24.3%  `void marlin::Marlin<1125899906909960l, 562949953487106l, 1125899906909960l, 28147497671728`
    - 17.4%  `void marlin::Marlin<1125899906909960l, 562949953487106l, 1125899906909960l, 28147497671728`
    - 5.4%  `void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false`
    - 4.2%  `void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, fals`
- `bf16`: marlin fallback `False`, FP4-kernel share `-`, Marlin share `-`; sanity answer: _The capital of France is Paris._
    - 63.9%  `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv`
    - 22.1%  `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv`
    - 3.0%  `void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false`
    - 2.5%  `void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, fals`
    - 1.1%  `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_vi`

## KV capacity

| precision | KV tokens | max concurrency at 8192 |
|---|---|---|
| nvfp4 | 156672 | 19.12 |
| bf16 | 153600 | 18.75 |

## Throughput, NVFP4 / BF16 on the same shape

| point | BF16 tok/s | NVFP4 tok/s | **ratio** | TTFT mean BF16/NVFP4 ms | TTFT p99 BF16/NVFP4 ms | TPOT BF16/NVFP4 ms |
|---|---|---|---|---|---|---|
| A_c1 | 152.5 | 214.9 | **1.41** | 35.1/53.1 | 47.2/65.6 | 6.10/3.87 |
| A_c16 | 1349.3 | 1486.4 | **1.10** | 91.7/146.9 | 105.7/222.4 | 10.47/8.48 |
| B_isl2048 | 441.1 | 520.2 | **1.18** | 113.5/111.2 | 261.9/261.1 | 14.82/12.11 |
| B_isl512 | 818.6 | 1003.8 | **1.23** | 61.2/83.4 | 74.9/141.5 | 7.99/5.49 |
| C_c1 | 11.7 | 15.8 | **1.35** | 84.7/62.7 | 90.8/69.0 | -/- |
| C_c8 | 57.0 | 85.1 | **1.49** | 132.8/87.4 | 177.5/121.6 | -/- |
| sharegpt_c1 | 161.1 | 246.2 | **1.53** | 28.7/32.5 | 35.4/53.6 | 5.98/3.82 |
| sharegpt_c32 | 1156.7 | 1618.8 | **1.40** | 138.9/143.2 | 145.3/150.1 | 8.97/6.74 |
| sharegpt_c8 | 767.2 | 1076.2 | **1.40** | 46.2/48.0 | 82.1/74.8 | 7.43/5.31 |

## Is the GPU the bottleneck? (H2d)

| run | GPU util % | running max | waiting max | busiest CPU core % | min SM clock MHz |
|---|---|---|---|---|---|
| bf16_A_c1 (bf16) | 29 | 1.0 | 0.0 | 100 | 1785 |
| bf16_A_c16 (bf16) | 4 | 16.0 | 0.0 | 50 | 1635 |
| bf16_B_isl2048 (bf16) | 8 | 8.0 | 0.0 | 100 | 1575 |
| bf16_B_isl512 (bf16) | 6 | 8.0 | 0.0 | 40 | 1995 |
| bf16_C_c1 (bf16) | 5 | 0.0 | 0.0 | 25 | 1155 |
| bf16_C_c8 (bf16) | - | 2.0 | 0.0 | 100 | 2025 |
| bf16_sharegpt_c1 (bf16) | 56 | 1.0 | 0.0 | 100 | 1590 |
| bf16_sharegpt_c32 (bf16) | 17 | 23.0 | 0.0 | 40 | 1710 |
| bf16_sharegpt_c8 (bf16) | 19 | 8.0 | 0.0 | 75 | 1725 |
| nvfp4_A_c1 (nvfp4) | 23 | 1.0 | 0.0 | 48 | 2025 |
| nvfp4_A_c16 (nvfp4) | 4 | 16.0 | 0.0 | 100 | 1785 |
| nvfp4_B_isl2048 (nvfp4) | 4 | 8.0 | 0.0 | 100 | 1455 |
| nvfp4_B_isl512 (nvfp4) | 4 | 0.0 | 0.0 | 100 | 1995 |
| nvfp4_C_c1 (nvfp4) | 2 | 0.0 | 0.0 | 50 | 1680 |
| nvfp4_C_c8 (nvfp4) | - | 0.0 | 0.0 | 100 | 2040 |
| nvfp4_sharegpt_c1 (nvfp4) | 44 | 1.0 | 0.0 | 100 | 2010 |
| nvfp4_sharegpt_c32 (nvfp4) | 12 | 29.0 | 0.0 | 100 | 1755 |
| nvfp4_sharegpt_c8 (nvfp4) | 14 | 8.0 | 0.0 | 67 | 1995 |

## Amdahl ceiling

- linear (GEMM) share of BF16 kernel time p = **0.875**; ceiling with weights 3.56x smaller: **2.70x**; ceiling with infinitely fast linears: 8.02x
- kernel-time ratio BF16/NVFP4 (one request, batch 1): 1.64x; observed end-to-end at A_c1: 1.41x

## Detectors

- same-number flags: `[]`; equal KV capacity flag: `False`; flags dropped from `vllm serve`: `[]`

## Deviations from the task file

- number of prompts grows with concurrency (8*C, min 40, max 1000) instead of 1000 everywhere: 1000 prompts at C=1 is hours
- one server per precision: the kernel profile (gate, categories, Amdahl) is taken with CUDA graphs ON, batch 1, instead of a separate --enforce-eager server (saves 2 server starts)
- FP8 skipped in the first round (as the task file says)
