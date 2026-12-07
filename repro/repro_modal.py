"""Run repro_fp4_autotune.py on a Modal RTX PRO 6000 (sm_120) with stock FlashInfer, NO vLLM, NO custom hook.
Two FlashInfer versions (old = what the earlier vLLM run used, new = latest release) so the version effect is separated.
Cost control: price 0.000842 $/s; each function has a hard timeout of 600 s (worst case $0.505 each, ~$1.01 both);
each subprocess is also limited, and the function exits early when its time budget is gone. Everything is logged to the volume
nvfp4-b200-results under repro/<run_id>/ and printed.
Launch: modal run --detach repro/repro_modal.py     (the entrypoint only spawn()s and returns)"""
import os, subprocess, sys, time, json
import modal

PRICE = 0.000842
RUN_ID = os.environ.get("REPRO_RUN_ID", time.strftime("%m%d_%H%M%S"))
HERE = os.path.dirname(os.path.abspath(__file__))
rvol = modal.Volume.from_name("nvfp4-b200-results", create_if_missing=True, version=2)
app = modal.App("fp4-autotune-repro")


def image(fi_ver):
    return (modal.Image.from_registry("nvidia/cuda:13.5.0-devel-ubuntu24.04", add_python="3.12").apt_install("build-essential", "procps", "ninja-build")
            .pip_install("torch", extra_index_url="https://download.pytorch.org/whl/cu130")
            .pip_install(f"flashinfer-python=={fi_ver}", f"flashinfer-jit-cache=={fi_ver}", "ninja",
                         extra_index_url="https://flashinfer.ai/whl/cu130")
            .env({"CUDA_HOME": "/usr/local/cuda"})
            .add_local_file(os.path.join(HERE, "repro_fp4_autotune.py"), "/root/repro_fp4_autotune.py"))


def _run(fi_ver, run_id, steps="all"):
    t0 = time.time(); out = f"/results/repro/{run_id}/fi_{fi_ver}"; os.makedirs(out, exist_ok=True)
    def sh(name, cmd, env_extra, limit):
        left = 420 - (time.time() - t0)
        if left < 30:
            return {"name": name, "skipped": "time budget gone"}
        env = {**os.environ, **env_extra}
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env, timeout=min(limit, left)) if True else None
        open(f"{out}/{name}.log", "w").write(f"$ {cmd}  env+={env_extra}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}\n--- rc={p.returncode}\n")
        rvol.commit(); print(f"##### {name} rc={p.returncode}\n{p.stdout}\n{p.stderr[-3000:]}", flush=True)
        return {"name": name, "rc": p.returncode}
    res = []
    try:
        res.append(sh("0_env", "date -u; nvidia-smi -q; echo ---ENV; env | sort; echo ---NVCC; which nvcc; nvcc --version; ls /usr/local/cuda/include/cuda_runtime.h /usr/local/cuda/include/cuda_fp16.h; echo ---PIP; pip freeze; echo ---PY; python -V", {}, 90))
        if steps == "all": res.append(sh("1_cutlass_default", "python -I /root/repro_fp4_autotune.py cutlass", {}, 300))
        if steps == "all": res.append(sh("2_cutlass_no_streamk", "python -I /root/repro_fp4_autotune.py cutlass", {"FLASHINFER_FP4_GEMM_DISABLE_STREAM_K": "1"}, 300))
        res.append(sh("3_cutlass_debuglog", "python -I /root/repro_fp4_autotune.py cutlass", {"FLASHINFER_LOGGING_LEVEL": "debug"}, 300))
        if steps == "all": res.append(sh("4_backend_auto", "python -I /root/repro_fp4_autotune.py auto", {}, 300))
    except Exception as e:                       # incl. TimeoutExpired: record and stop, never hang
        res.append({"error": repr(e)})
    sh("9_jit_logs", "ls -la ~/.cache/flashinfer/*/ 2>&1 | head -50; for f in $(find ~/.cache/flashinfer /root/.cache -name 'flashinfer_jit.log' 2>/dev/null); do echo \"== $f\"; cat $f; done", {}, 60)
    sec = time.time() - t0
    summ = {"fi": fi_ver, "seconds": round(sec), "usd_est": round(sec * PRICE, 3), "steps": res}
    open(f"{out}/summary.json", "w").write(json.dumps(summ, indent=1)); rvol.commit(); print("SUMMARY", summ, flush=True)
    return summ


@app.function(image=image("0.7.3"), gpu="RTX-PRO-6000", volumes={"/results": rvol}, timeout=480)
def run_old(run_id, steps="all"): return _run("0.7.3", run_id, steps)


@app.function(image=image("0.7.6.post1"), gpu="RTX-PRO-6000", volumes={"/results": rvol}, timeout=480)
def run_new(run_id, steps="all"): return _run("0.7.6.post1", run_id, steps)


@app.local_entrypoint()
def main():
    st = os.environ.get("REPRO_STEPS", "all")
    b = (run_old if os.environ.get('REPRO_OLD') else run_new).spawn(RUN_ID, st)   # one version per launch (REPRO_OLD=1 -> 0.7.3)
    print(f"spawned run_id={RUN_ID}: fn={b.object_id}; results: modal volume ls nvfp4-b200-results repro/{RUN_ID}")
