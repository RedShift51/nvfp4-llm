# NVFP4 vs BF16: `rtx6000_load` run `1203_150545`

- GPU: `NVIDIA RTX PRO 6000 Blackwell Server Edition`, capability `(12, 0)`, torch `2.14.0+cu130 cuda 13.0`, Version: 0.34.0
- stack: `compressed-tensors                       0.17.0; flashinfer-jit-cache                     0.7.3+cu130; flashinfer-jit-cache-sm100a              0.7.3+cu130; flashinfer-jit-cache-sm103a              0.7.3+cu130; flashinfer-jit-cache-sm120f              0.7.3+cu130; flashinfer-jit-cache-sm80                0.7.3+cu130; flashinfer-jit-cache-sm89                0.7.3+cu130; flashinfer-jit-cache-sm90a               0.7.3+cu130; flashinfer-python                        0.7.3; nvidia-cutlass-dsl                       4.8.0; nvidia-cutlass-dsl-libs-base             4.8.0; nvidia-cutlass-dsl-libs-core             4.8.0; nvidia-cutlass-dsl-libs-cu12             4.8.0; nvidia-cutlass-dsl-libs-cu13             4.8.0; transformers                             5.22.2`
- **фактически потрачено: 2101 GPU-секунд (RTX_PRO_6000) = $1.769**  (restarts: 0, truncated: False)

## FP4 gate

- FP4 kernels confirmed in the NVFP4 profile: **True** (required on this GPU: True)
- `nvfp4`: marlin fallback `False`, FP4-kernel share `0.892`, Marlin share `-`; sanity answer: _The capital of France is Paris._
    - 85.3%  `_ZN7cutlass13device_kernelINS_4gemm6kernel13GemmUniversalIN4cute5tupleIJiiiiEEENS1_10colle`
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
| sharegpt_c128_r2 | 1206.5 | 2360.2 | **1.96** | 721.8/258.0 | 5466.7/1341.3 | 97.54/49.67 |
| sharegpt_c128_r3 | 1220.9 | 2510.4 | **2.06** | 537.8/189.3 | 3514.4/451.7 | 96.27/44.34 |
| sharegpt_c256_r2 | 1296.6 | 2555.0 | **1.97** | 8488.2/781.7 | 19005.1/3544.7 | 159.53/93.01 |
| sharegpt_c256_r3 | 1291.6 | 2751.0 | **2.13** | 8641.8/403.5 | 18976.3/942.5 | 157.91/78.14 |
| sharegpt_c64_r2 | 818.8 | 1705.2 | **2.08** | 445.8/196.8 | 2909.5/1099.9 | 66.24/31.32 |
| sharegpt_c64_r3 | 819.1 | 1714.9 | **2.09** | 447.8/182.6 | 2910.3/935.0 | 66.13/30.85 |

## Is the GPU the bottleneck? (H2d)

`busiest core mean` is the mean over the run of the busiest CPU core (the honest number); `busiest core peak` is a single-sample maximum (usually one spike at the start of a bench) and says little. GPU stats are read from the per-point raw JSON when the summary row lacks them (rows of a resumed pass carry none).

| run | GPU util % | running max | waiting max | busiest core mean % | busiest core peak % | min SM clock MHz |
|---|---|---|---|---|---|---|
| bf16_sharegpt_c128_r2 (bf16) | 90 | 128.0 | 58.0 | 9.8 | 100 | 2257 |
| bf16_sharegpt_c128_r3 (bf16) | 90 | 128.0 | 27.0 | 9.7 | 27 | 2265 |
| bf16_sharegpt_c256_r2 (bf16) | 90 | 256.0 | 151.0 | 9.5 | 100 | 2257 |
| bf16_sharegpt_c256_r3 (bf16) | 90 | 253.0 | 160.0 | 9.5 | 100 | 2250 |
| bf16_sharegpt_c64_r2 (bf16) | 89 | 64.0 | 14.0 | 9.0 | 100 | 2257 |
| bf16_sharegpt_c64_r3 (bf16) | 89 | 64.0 | 20.0 | 8.6 | 100 | 2257 |
| nvfp4_sharegpt_c128_r2 (nvfp4) | 82 | 128.0 | 6.0 | 10.5 | 100 | 2317 |
| nvfp4_sharegpt_c128_r3 (nvfp4) | 81 | 128.0 | 0.0 | 10.3 | 100 | 2325 |
| nvfp4_sharegpt_c256_r2 (nvfp4) | 82 | 256.0 | 121.0 | 10.7 | 100 | 2332 |
| nvfp4_sharegpt_c256_r3 (nvfp4) | 80 | 256.0 | 0.0 | 11.8 | 100 | 2257 |
| nvfp4_sharegpt_c64_r2 (nvfp4) | 79 | 64.0 | 25.0 | 9.9 | 40 | 2332 |
| nvfp4_sharegpt_c64_r3 (nvfp4) | 79 | 64.0 | 0.0 | 9.4 | 28 | 2317 |

## Amdahl ceiling

- linear (GEMM) share of BF16 kernel time p = **0.963**; ceiling with weights 3.56x smaller: **3.25x**; ceiling with infinitely fast linears: 27.19x
- kernel-time ratio BF16/NVFP4 (one request, batch 1): 1.94x; observed end-to-end at A_c1: -x

## Detectors

- same-number flags: `[]`; equal KV capacity flag: `False`; flags dropped from `vllm serve`: `[]`

## Deviations from the task file

- slice B top point uses ISL=8000, not 8192: --max-model-len is 8192 and OSL=128 must fit
- number of prompts grows with concurrency (8*C, min 40, max 1000) instead of 1000 everywhere: 1000 prompts at C=1 is hours
- one server per precision: the kernel profile (gate, categories, Amdahl) is taken with CUDA graphs ON, batch 1, instead of a separate --enforce-eager server (saves 2 server starts)
- FP8 skipped in the first round (as the task file says)
