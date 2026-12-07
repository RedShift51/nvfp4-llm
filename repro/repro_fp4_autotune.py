"""Standalone repro: does the FlashInfer autotuner store winners for fp4_gemm (mm_fp4) on this GPU?
Usage: python repro_fp4_autotune.py [backend]   (default backend: cutlass)
Prints versions, then the autotuner state (private attributes, read with getattr) after each autotuned call."""
import os, sys, logging, torch, torch.nn.functional as F
import flashinfer
from flashinfer import autotune, mm_fp4, nvfp4_quantize, SfLayout
from flashinfer.autotuner import AutoTuner

backend = sys.argv[1] if len(sys.argv) > 1 else "cutlass"
print("flashinfer", flashinfer.__version__, "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| gpu", torch.cuda.get_device_name(), "| capability", torch.cuda.get_device_capability(), "| backend", backend)
print("env", {k: v for k, v in os.environ.items() if k.startswith("FLASHINFER")})
if os.environ.get("REPRO_DEBUG"):
    logging.getLogger("flashinfer.jit").setLevel(logging.DEBUG)
    for h in logging.getLogger("flashinfer.jit").handlers: h.setLevel(logging.DEBUG)

def state(tag):
    t = AutoTuner.get()
    print(f"[{tag}] dirty={getattr(t, '_dirty', '?')} cache={len(getattr(t, 'profiling_cache', {}))} "
          f"winners={len(t._winner_cache())}", flush=True)

state("before")
for m, n, k in [(1, 4096, 4096), (16, 4096, 4096), (256, 4096, 4096), (2048, 4096, 11008)]:
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16); b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    sa = (448 * 6) / a.float().abs().max(); sb = (448 * 6) / b.float().abs().max()
    a4, a_s = nvfp4_quantize(a, sa, sfLayout=SfLayout.layout_128x4, do_shuffle=False)
    b4, b_s = nvfp4_quantize(b, sb, sfLayout=SfLayout.layout_128x4, do_shuffle=False)
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    with autotune(True):
        mm_fp4(a4, b4.T, a_s, b_s.T, 1.0 / (sa * sb), torch.bfloat16, out, block_size=16,
               use_8x4_sf_layout=False, backend=backend, use_nvfp4=True, skip_check=False)
    torch.cuda.synchronize()
    cos = F.cosine_similarity((a @ b.T).float().reshape(-1), out.float().reshape(-1), dim=0).item()
    state(f"m={m} n={n} k={k} cos={cos:.4f}")
print("done")
