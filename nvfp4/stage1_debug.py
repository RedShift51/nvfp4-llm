"""Stage 1: debug the plumbing on an L4 ($0.80/h) with Qwen3-0.6B (BF16 vs W4A4 NVFP4). Weights come from the Volume (stage 0).
Checks: flag names of `vllm serve` / `vllm bench serve`, output parsing, per-run JSON, profiler, FP4 gate, same-number detector.
L4 is sm_89 (no FP4 tensor cores), so the FP4 gate is EXPECTED to fail on the NVFP4 model: that is the negative test of the gate.

Run: modal run nvfp4/stage1_debug.py
"""
import json
import time

import modal
from common import CostGuard, build_image, RESULTS_VOL_NAME, VOL_NAME, model_dir

app = modal.App("nvfp4-b200-stage1")
wvol = modal.Volume.from_name(VOL_NAME, version=2)
rvol = modal.Volume.from_name(RESULTS_VOL_NAME, create_if_missing=True, version=2)
image = build_image()
MAX_S = 9 * 60                   # hard cap: 9 min of L4 = $0.12


def _commit():
    try:
        rvol.commit()
    except Exception as e:          # e.g. reload refused because the sidecar log is open: must not mask the report
        print("volume commit failed:", e)


@app.function(image=image, gpu="L4", volumes={"/weights": wvol, "/results": rvol}, timeout=int(MAX_S * 1.1), scaledown_window=2)
def run(keys: list) -> dict:
    import harness as H
    H.setup_logging("stage1", commit=rvol.commit)
    guard = CostGuard("L4", MAX_S)
    rep = {"stage": 1, "env": H.env_snapshot(expect_cap=None), "runs": [], "discrepancies": [], "models": {}}
    rep["bench_help_head"] = H.bench_help()[:6000]
    sg = "/weights/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json"
    rows = []
    try:
        for key in keys:                      # (shuffled order matters only on the real grid)
            md = model_dir(key)
            srv = H.Server(md, key, extra_args=H.profiler_arg(f"/tmp/prof_{key}"))
            m = {"dropped_flags": srv.dropped, "cmd": srv.cmd}
            rep["models"][key] = m
            try:
                guard.check(f"{key} before wait"); m["ready_s"] = srv.wait_ready(guard.remaining(600))
            except Exception as e:                                 # the expected outcome for FP4 on sm_89 may be a refusal: record it
                m["server_error"] = str(e)[-3000:]
                srv.stop(); json.dump(rep, open(f"/results/stage1_{key}_server_error.json", "w"), indent=1)
                continue
            m["startup"] = srv.startup_facts()
            m["precision_check"] = srv.assert_precision("nvfp4" if "nvfp4" in key else "bf16", native_fp4=False)
            m["sanity_answer"] = H.chat("What is the capital of France? Answer in one sentence.")
            m["profile"] = H.profile_one_request(f"/tmp/prof_{key}")
            sg_args = f"--dataset-name sharegpt --dataset-path {sg}"
            H.bench_serve(f"s1_{key}_warm", md, sg_args, 8, 50, {"warmup": True, "model": key}, extra="", timeout=guard.remaining(240))
            for c in (8, 32):
                guard.check(f"{key} C={c}")
                rec = H.bench_serve(f"s1_{key}_sharegpt_c{c}", md, sg_args, c, 100, {"model": key, "C": c, "dataset": "sharegpt"}, timeout=guard.remaining(240))
                rows.append(H.summarize(rec))
            rec = H.bench_serve(f"s1_{key}_random_c8", md, "--dataset-name random --random-input-len 256 --random-output-len 64",
                                8, 64, {"model": key, "C": 8, "dataset": "random 256/64"}, timeout=guard.remaining(240))
            rows.append(H.summarize(rec))
            srv.stop()
            _commit()
    except Exception:
        import traceback
        rep["error"] = traceback.format_exc()
        H.log.error("run failed:\n%s", rep["error"])
    finally:
        rep["rows"] = rows
        rep["same_number_flags"] = H.same_number_flags(rows)
        rep["cost"] = guard.report()
        json.dump(rep, open(f"/results/stage1_report_{'_'.join(keys)}.json", "w"), indent=1)
        try:
            H.kill_all_vllm()          # never leave a GPU server alive on the error path
        except Exception:
            pass
        _commit()
    print(rep["cost"])
    return rep


@app.local_entrypoint()
def main(keys: str = "dbg_bf16,dbg_nvfp4"):
    rep = run.remote(keys.split(","))
    json.dump(rep, open("stage1_report.json", "w"), indent=1)
    print(rep.get("error")); print(json.dumps({k: rep[k] for k in ("cost", "same_number_flags", "rows")}, indent=1))
    for k, m in rep["models"].items():
        print(k, "| error:", (m.get("server_error") or "")[-400:], "| startup:", json.dumps(m.get("startup"))[:600],
              "| fp4_confirmed:", (m.get("profile") or {}).get("fp4_path_confirmed"), "| sanity:", m.get("sanity_answer"))
