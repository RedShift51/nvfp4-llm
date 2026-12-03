"""Shared config for the NVFP4-on-B200 experiment: app pieces, volumes, pinned revisions, cost guard."""
import os
import time

# $/s from the task file
PRICE_PER_S = {"B200": 0.001736, "RTX_PRO_6000": 0.000842, "L4": 0.000222, "CPU": 0.0}
HARD_CAP_USD = 15.0
TARGET_USD = 8.0

VOL_NAME = "nvfp4-b200-weights"      # model weights + ShareGPT, downloaded once (stage 0)
CACHE_VOL_NAME = "nvfp4-b200-cache"      # vllm/inductor/triton/flashinfer compile caches (per GPU arch; warm after the first run)
RESULTS_VOL_NAME = "nvfp4-b200-results"  # per-run JSONs, written right after each run

# Pinned revisions (resolved from the HF API on 2026-11-30)
MODELS = {
    "bf16":      ("Qwen/Qwen3-32B",              "9216db5781bf21249d130ec9da846c4624c16137"),
    "nvfp4":     ("RedHatAI/Qwen3-32B-NVFP4",    "10a4cab9378ab938be865492b96ff42faff11c3f"),
    # stage-1 debug pair: same base model (Qwen3-0.6B), W4A4 compressed-tensors nvfp4
    "dbg_bf16":  ("Qwen/Qwen3-0.6B",             "c1899de289a04d12100db370d81485cdf75e47ca"),
    "dbg_nvfp4": ("mgoin/Qwen3-0.6B-NVFP4",      "545def2dd2492f4abd75435ccde6dd93d1d93e34"),
}
SHAREGPT = ("anon8231489123/ShareGPT_Vicuna_unfiltered", "ShareGPT_V3_unfiltered_cleaned_split.json")


def model_dir(key: str) -> str:
    repo, rev = MODELS[key]
    return f"/weights/hf/{repo}/{rev or 'main'}"


class CostGuard:
    """Tracks GPU seconds in one function call; raises when the wall-time budget is exceeded."""
    def __init__(self, gpu: str, max_seconds: float):
        self.gpu, self.max_seconds, self.t0 = gpu, max_seconds, time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0

    def remaining(self, cap: float = 1e9) -> float:
        """Seconds left in the budget (min `cap`), floored at 1: pass to wait/bench timeouts so no wait can outlive the guard."""
        return max(1.0, min(cap, self.max_seconds - self.elapsed()))

    def check(self, where: str = ""):
        if self.elapsed() > self.max_seconds:
            raise TimeoutError(f"budget guard: {self.elapsed():.0f}s > {self.max_seconds:.0f}s at {where}; saving what exists and stopping")

    def report(self) -> str:
        s = self.elapsed()
        return f"фактически потрачено: {s:.0f} GPU-секунд ({self.gpu}) = ${s * PRICE_PER_S[self.gpu]:.3f}"


def build_image(extra_env=None):
    """One image for every stage: vllm 0.34.0 + FlashInfer 0.7.3 AOT kernels (sm_89 / sm_100a / sm_120f), nvcc + ninja visible to vllm.
    The build FAILS if vllm would still print 'FlashInfer kernels are disabled' (that would measure a different backend)."""
    import modal
    return (modal.Image.debian_slim(python_version="3.12").apt_install("build-essential", "procps")
            .pip_install("vllm==0.34.0", "pandas", "datasets")
            .pip_install("flashinfer-jit-cache==0.7.3", "ninja", extra_index_url="https://flashinfer.ai/whl/cu130")
            .run_commands(  # vllm looks for nvcc in CUDA_HOME / PATH / /usr/local/cuda; the pip nvcc lives under site-packages/nvidia
                "NV=$(find / -name nvcc -type f -path '*nvidia*' 2>/dev/null | head -1); echo nvcc=$NV; test -n \"$NV\"; "
                "mkdir -p /usr/local/cuda/bin && ln -sf $NV /usr/local/cuda/bin/nvcc",
                "python -c \"from vllm.utils.flashinfer import has_flashinfer, has_flashinfer_cubin; "
                "print('cubin', has_flashinfer_cubin()); assert has_flashinfer(), 'flashinfer still disabled'\"")
            .env({"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "CUDA_HOME": "/usr/local/cuda", "VLLM_CACHE_ROOT": "/cache/vllm", "TORCHINDUCTOR_CACHE_DIR": "/cache/inductor", "TRITON_CACHE_DIR": "/cache/triton", "FLASHINFER_WORKSPACE_BASE": "/cache", "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": "/cache/flashinfer_autotune", "FI_PERSIST_DIR": "/cache/fi_tune", **(extra_env or {})})
            .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fi_persist_hook.py"), "/usr/local/lib/python3.12/site-packages/fi_persist_hook.py", copy=True)
            .run_commands("echo 'import fi_persist_hook' > /usr/local/lib/python3.12/site-packages/fi_persist.pth")
            .add_local_python_source("common", "harness"))