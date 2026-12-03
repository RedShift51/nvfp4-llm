"""Stages 2/3 + the L4 smoke test: the full measurement program, one script, three profiles.

  NVFP4_PROFILE=l4_smoke modal run --detach nvfp4/bench_main.py      # Qwen3-0.6B, tiny grid, ~$0.2: verifies the whole path
  NVFP4_PROFILE=rtx6000  modal run --detach nvfp4/bench_main.py      # Qwen3-32B on RTX PRO 6000 (sm_120), ~$2
  NVFP4_PROFILE=b200     modal run --detach nvfp4/bench_main.py      # Qwen3-32B on B200 (sm_100), ~$5

Order inside one run (per task file): env snapshot -> [per precision: eager server + torch profiler = FP4 gate, sanity answer,
kernel categories] -> [per precision: clean server, warm-up, grid in shuffled order] -> ratios, KV capacity, detectors, Amdahl.
Every run writes its own JSON at once; the sidecar log /results/debug_<profile>.log is pushed to the volume every 20 s.
"""
import re
import json
import os
import random
import threading
import time
import traceback

import modal
from common import PRICE_PER_S, CACHE_VOL_NAME, CostGuard, RESULTS_VOL_NAME, VOL_NAME, build_image, model_dir

PROFILE = os.environ.get("NVFP4_PROFILE", "l4_smoke")
TUNE_MIN = int(os.environ.get("NVFP4_TUNE_MIN", "40"))


def _n_for(c, lo, hi=1000, k=8):
    """Prompts per run grow with concurrency. The task file says 1000 everywhere, but 1000 prompts at C=1 on a 32B model is hours."""
    return max(lo, min(hi, k * c))


def _grid(kind):
    g = []
    if kind == "smoke":
        for c in (1, 8, 32):
            g.append(dict(name=f"sharegpt_c{c}", ds="sharegpt", c=c, n=32))
        for c in (1, 16):
            g.append(dict(name=f"A_c{c}", ds="random", isl=512, osl=64, c=c, n=32))
        for isl in (512, 2048):
            g.append(dict(name=f"B_isl{isl}", ds="random", isl=isl, osl=32, c=8, n=32))
        for c in (1, 8):
            g.append(dict(name=f"C_c{c}", ds="random", isl=2048, osl=1, c=c, n=24))
        return g
    for c in (1, 8, 32, 64, 128, 256):
        g.append(dict(name=f"sharegpt_c{c}", ds="sharegpt", c=c, n=_n_for(c, 40)))
    for c in (1, 8, 32, 64, 128):                                   # slice A: batch grows, context fixed
        g.append(dict(name=f"A_c{c}", ds="random", isl=1024, osl=256, c=c, n=max(2 * c, 32)))
    for isl in (512, 2048, 4096, 8000):                             # slice B: context grows (8000, not 8192: max-model-len is 8192 and OSL=128)
        g.append(dict(name=f"B_isl{isl}", ds="random", isl=isl, osl=128, c=32, n=64))
    for c in (1, 8, 32):                                            # slice C: prefill only
        g.append(dict(name=f"C_c{c}", ds="random", isl=4096, osl=1, c=c, n=max(3 * c, 24)))
    return g


def _rep_grid():
    """Completion run: the one missing point (B_isl8000, measured for both precisions in this run) + two more repeats of three anchor points
    (the first measurement of each is in run 1203_112853, so the three together give a spread). Same parameters as in _grid("full")."""
    g = [dict(name="B_isl8000", ds="random", isl=8000, osl=128, c=32, n=64)]
    for k in (2, 3):
        if k == 2:                                                  # A_c1 is slow (BF16 ~6.5 min per run): one repeat only, to stay inside the budget
            g.append(dict(name=f"A_c1_r{k}", ds="random", isl=1024, osl=256, c=1, n=32))
        g.append(dict(name=f"sharegpt_c32_r{k}", ds="sharegpt", c=32, n=_n_for(32, 40)))
        g.append(dict(name=f"C_c1_r{k}", ds="random", isl=4096, osl=1, c=1, n=24))
    return g


def _load_grid():
    """TTFT under load: ShareGPT at the concurrencies where BF16 enters saturation, two more repeats (the original measurement is in
    run 1203_112853), per-request TTFTs saved (--save-detailed) so medians and tails can be computed, not only the noisy mean."""
    g = []
    for k in (2, 3):
        for c in (64, 128, 256):
            g.append(dict(name=f"sharegpt_c{c}_r{k}", ds="sharegpt", c=c, n=_n_for(c, 40)))
    return g


PROFILES = {
    "l4_smoke": dict(gpu="L4", price="L4", cap=(8, 9), models={"bf16": "dbg_bf16", "nvfp4": "dbg_nvfp4"}, max_s=20 * 60,
                     cpu=None, ready_timeout=600, gate_required=False, warm=16, grid=_grid("smoke"), precision_order=["nvfp4", "bf16"], bench_timeout=240),
    "rtx6000": dict(gpu="RTX-PRO-6000", price="RTX_PRO_6000", cap=(12, 0), models={"bf16": "bf16", "nvfp4": "nvfp4"}, max_s=40 * 60,
                    cpu=8, ready_timeout=900, gate_required=True, warm=50, grid=_grid("full"), precision_order=["nvfp4", "bf16"], bench_timeout=900),
    "rtx6000_rep": dict(gpu="RTX-PRO-6000", price="RTX_PRO_6000", cap=(12, 0), models={"bf16": "bf16", "nvfp4": "nvfp4"}, max_s=38 * 60,
                        cpu=8, ready_timeout=900, gate_required=True, warm=50, grid=_rep_grid(), precision_order=["nvfp4", "bf16"], bench_timeout=900),
    "rtx6000_load": dict(gpu="RTX-PRO-6000", price="RTX_PRO_6000", cap=(12, 0), models={"bf16": "bf16", "nvfp4": "nvfp4"}, max_s=40 * 60,
                         cpu=8, ready_timeout=900, gate_required=True, warm=50, grid=_load_grid(), precision_order=["nvfp4", "bf16"], bench_timeout=900),
    # Pass 1 (and 2, 3...): ONLY build the FlashInfer fp4_gemm autotune cache. NVFP4 server start, wait until ready (= autotune finished),
    # commit the cache volume, stop. FlashInfer's managed store publishes every tuned op as its own file, the cache volume is committed
    # every 30 s, so a timeout loses nothing: the next pass resumes from the ops already tuned. Hard cap 45 min = ~$2.3.
    "rtx6000_tune": dict(gpu="RTX-PRO-6000", price="RTX_PRO_6000", cap=(12, 0), models={"bf16": "bf16", "nvfp4": "nvfp4"}, max_s=(TUNE_MIN + 5) * 60,
                         cpu=8, ready_timeout=TUNE_MIN * 60, gate_required=False, warm=50, grid=_grid("full"), precision_order=["nvfp4"], bench_timeout=900, tune_only=True),
    "b200": dict(gpu="B200", price="B200", cap=(10, 0), models={"bf16": "bf16", "nvfp4": "nvfp4"}, max_s=55 * 60,
                 cpu=8, ready_timeout=1500, gate_required=True, warm=50, grid=_grid("full"), precision_order=["nvfp4", "bf16"], bench_timeout=900),
}
CFG = PROFILES[PROFILE]
# the measurement run: fp4_gemm autotune skipped (on sm_120 it produced no winners in 6 full passes, ~2 min each, so it only burned GPU time),
# and the cache-persistence hook is switched off so it cannot influence the numbers
BENCH_ENV = {"VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS": "fp4_gemm", "FI_PERSIST_DIR": ""} if PROFILE in ("rtx6000", "rtx6000_rep", "rtx6000_load") else {}

app = modal.App(f"nvfp4-bench-{PROFILE}")
wvol = modal.Volume.from_name(VOL_NAME, version=2)
rvol = modal.Volume.from_name(RESULTS_VOL_NAME, create_if_missing=True, version=2)
cvol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True, version=2)
RESULTS_ROOT = "/results"                                          # module-level so a local test can redirect it
SHAREGPT = "/weights/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json"


def _dataset_args(pt):
    if pt["ds"] == "sharegpt":
        return f"--dataset-name sharegpt --dataset-path {SHAREGPT}"
    return f"--dataset-name random --random-input-len {pt['isl']} --random-output-len {pt['osl']}"


def _valid_json(path):
    """True only for a readable, complete JSON file (a hard kill can leave a half-written one)."""
    try:
        json.load(open(path))
        return True
    except Exception:
        return False


def _amdahl(prof_b, prof_n, observed_ratio):
    """Ceiling on the end-to-end speedup if only the linear layers got faster. p = BF16 GEMM share of kernel time (an UPPER bound:
    it includes the unquantized lm_head). s_mem = BF16/NVFP4 weight bytes (16 / 4.5 bits incl. scales) = the decode-time speedup limit of those layers."""
    if not prof_b or not prof_n or "category_share" not in prof_b or "category_share" not in prof_n:
        return {"error": "missing profiles"}
    p = prof_b["category_share"].get("gemm_other", 0.0)
    s_mem = 16 / 4.5
    f = lambda s: 1 / ((1 - p) + p / s)
    out = {"p_linear_bf16": p, "ceiling_s_mem": f(s_mem), "ceiling_s_inf": 1 / (1 - p) if p < 1 else None, "s_mem": s_mem,
           "kernel_time_ratio_bf16_over_nvfp4": prof_b["total_kernel_us"] / prof_n["total_kernel_us"], "observed_ratio_used": observed_ratio,
           "note": "p includes lm_head (not quantized) so the ceiling is generous; kernel_time_ratio is for ONE request at batch 1 (graph-mode)."}
    if observed_ratio and out["ceiling_s_inf"] and observed_ratio > out["ceiling_s_inf"] * 1.02:
        out["WARNING"] = "observed speedup exceeds the Amdahl ceiling with infinitely fast linear layers: measurement error, do not publish"
    return out


def _run(profile: str, run_id: str) -> dict:
    import harness as H
    assert profile == PROFILE, f"profile mismatch {profile} vs {PROFILE}"
    log = H.log
    H.setup_logging(profile, commit=rvol.commit)               # sidecar log stays in /results (shared by restarts)
    H.RESULTS = f"{RESULTS_ROOT}/{profile}_{run_id}"                  # per-run folder: a restart after preemption reuses finished points
    os.makedirs(H.RESULTS, exist_ok=True)
    marker, first, restarts = f"{H.RESULTS}/_started.json", time.time(), 0
    if os.path.exists(marker):
        m = json.load(open(marker)); first, restarts = m["first_start"], m["restarts"] + 1
        if os.environ.get("NVFP4_RESUME_RUN"):                 # deliberate second pass over a finished/stopped run: fresh time budget
            first = time.time()
        log.warning("RESTART #%d of run %s (preempted?): reusing finished points from %s", restarts, run_id, H.RESULTS)
    json.dump({"first_start": first, "restarts": restarts}, open(marker, "w"))
    try:
        rvol.commit()
    except Exception:
        log.exception("marker commit failed")
    if restarts > 2:
        log.error("too many restarts, refusing to spend more"); return {"profile": profile, "error": "too many restarts"}
    # budget is cumulative over restarts (wall time since the first start: queue time counts too, so this is conservative)
    guard = CostGuard(CFG["price"], max(60.0, CFG["max_s"] - (time.time() - first)))
    rep = {"profile": profile, "cfg": {k: v for k, v in CFG.items() if k != "grid"}, "discrepancies": [], "gate": {}, "kv": {},
           "rows": [], "eager": {}, "sanity": {}, "truncated": False, "t_start": time.time(), "run_id": run_id, "restarts": restarts}
    rep["env"] = H.env_snapshot(expect_cap=CFG["cap"])              # AssertionError here = wrong GPU, stop before any spend
    log.info("env: %s", json.dumps(rep["env"])[:1500])
    if profile != "l4_smoke":
        rep["discrepancies"].append("slice B top point uses ISL=8000, not 8192: --max-model-len is 8192 and OSL=128 must fit")
    rep["discrepancies"].append("number of prompts grows with concurrency (8*C, min 40, max 1000) instead of 1000 everywhere: 1000 prompts at C=1 is hours")
    rep["discrepancies"].append("one server per precision: the kernel profile (gate, categories, Amdahl) is taken with CUDA graphs ON, batch 1, instead of a separate --enforce-eager server (saves 2 server starts)")
    rep["autotune"] = ("FlashInfer fp4_gemm autotune SKIPPED (VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=fp4_gemm): on RTX PRO 6000 it yielded no tuned winners "
                       "in 6 full passes (cache=0, winners=0), so NVFP4 uses FlashInfer default tactics; reason not verified")
    rep["discrepancies"].append("FP8 skipped in the first round (as the task file says)")
    order = CFG["precision_order"]
    sg = f"--dataset-name sharegpt --dataset-path {SHAREGPT}"
    try:
        # ONE server per precision (2 starts instead of 4): CUDA graphs on, torch profiler idle except for the single gate request.
        # Order: gate (FP4 kernels in the profile, meaningful answer) -> warm-up -> shuffled grid. NVFP4 goes first so a failed gate
        # on Blackwell stops the run before the BF16 server is even started.
        grid = list(CFG["grid"])
        for prec in order:
            guard.check(f"server {prec}")
            md = model_dir(CFG["models"][prec])
            gate_file = f"{H.RESULTS}/{profile}_stage_gate_{prec}.json"
            point_file = lambda pt: f"{H.RESULTS}/{profile}_{prec}_{pt['name']}.json"
            if _valid_json(gate_file) and all(_valid_json(point_file(pt)) for pt in grid):
                g = json.load(open(gate_file))                    # restart after preemption: this precision is already complete
                rep["eager"][prec], rep["kv"][prec], rep["sanity"][prec] = g["eager"][prec], g["kv"][prec], g["sanity"][prec]
                if prec == "nvfp4":
                    rep["gate"] = g["gate"]
                for pt in grid:
                    rec = json.load(open(point_file(pt)))
                    row = H.summarize(rec)
                    row["gpu_extra"] = {k: v for k, v in rec["gpu"].items() if k in ("running_max", "waiting_max", "cpu_core_max_peak", "sm_clock_min", "power_mean")}
                    rep["rows"].append(row)
                log.info("RESUME: %s already complete (%d points), no server start", prec, len(grid))
                continue
            srv = H.Server(md, f"main_{prec}", extra_args=H.profiler_arg(f"/tmp/prof_{prec}"))
            stop_commit = threading.Event()

            def _commit_cache():                                # autotune/compile caches reach the volume every 30 s, not only at the end
                seen = 0
                while not stop_commit.wait(30):
                    try:
                        cvol.commit()
                    except Exception:
                        pass
                    try:                                        # visible proof that the autotune store is being filled
                        n = int(H.sh("stat -c %s /cache/fi_tune/partial_configs.json 2>/dev/null || echo 0").strip() or 0)
                        txt = open(srv.logpath, errors="replace").read()
                        warn = [l.strip()[:240] for l in txt.splitlines() if re.search(r"fi_persist|persist|managed autotune|Failed to|autotune cache", l, re.I)]
                        log.info("AUTOTUNE-STORE partial_file_bytes=%d | new server-log lines: %s", n, warn[max(seen, len(warn) - 3):])
                        fails = [l.split("failure while profiling:")[-1].strip()[:300] for l in txt.splitlines() if "failure while profiling" in l]
                        if fails:
                            log.info("TACTIC-FAILURES n=%d distinct=%d first=%s", len(fails), len({x[:120] for x in fails}), fails[:2])
                        seen = len(warn)
                    except Exception:
                        pass
            threading.Thread(target=_commit_cache, daemon=True).start()
            try:
                ready = srv.wait_ready(guard.remaining(CFG["ready_timeout"]))
                rep.setdefault("ready_s", {})[prec] = ready
                try:
                    cvol.commit()                                   # push the freshly built compile caches now, a preemption must not lose them
                except Exception:
                    log.exception("cache commit failed")
                if CFG.get("tune_only"):
                    rep["tune_only"] = {"ready_s": ready, "note": "autotune cache complete: server became ready"}
                    log.info("TUNE DONE: server ready after %.0fs, autotune cache committed; stopping (tune_only)", ready)
                    return rep
                facts = srv.startup_facts()
                rep["kv"][prec] = facts
                rep["eager"][prec] = {"ready_s": ready, "startup": facts,
                                      "precision_check": srv.assert_precision(prec, native_fp4=CFG["cap"][0] >= 10)}
                rep.setdefault("dropped_flags", srv.dropped)
                ans = H.chat("What is the capital of France? Answer in one sentence.")
                rep["sanity"][prec] = ans
                assert "paris" in ans.lower(), f"{prec}: sanity answer is not meaningful: {ans!r}"
                prof = H.profile_one_request(f"/tmp/prof_{prec}")
                rep["eager"][prec]["profile"] = prof
                log.info("GATE %s: fp4_confirmed=%s fp4_share=%.3f marlin=%.3f cats=%s", prec, prof.get("fp4_path_confirmed"),
                         prof.get("fp4_pattern_share", -1), prof.get("marlin_share", -1), prof.get("category_share"))
                for t in (prof.get("top") or [])[:10]:
                    log.info("   kernel %.3f %s", t["share"], t["name"][:120])
                if prec == "nvfp4":
                    rep["gate"] = {"fp4_path_confirmed": bool(prof.get("fp4_path_confirmed")), "required": CFG["gate_required"]}
                json.dump(rep, open(gate_file, "w"), indent=1, default=str)
                if prec == "nvfp4":
                    if CFG["gate_required"] and not rep["gate"]["fp4_path_confirmed"]:
                        rep["gate"]["verdict"] = "FP4 kernels NOT found in the NVFP4 profile: stop. This is the result."
                        log.error("GATE FAILED: %s", rep["gate"])
                        return rep
                log.info("KV %s: %s", prec, {k: v for k, v in facts.items() if k.startswith(("kv", "max"))})
                H.bench_serve(f"{profile}_{prec}_warmup", md, sg, 8, CFG["warm"], {"model": prec, "warmup": True},
                              timeout=guard.remaining(CFG["bench_timeout"]))
                pts = grid[:]
                random.Random(f"{profile}-{prec}").shuffle(pts)    # shuffled order: drift must not land on one point systematically
                for pt in pts:
                    guard.check(f"{prec} {pt['name']}")
                    meta = {"model": prec, "point": pt["name"], "ds": pt["ds"], "C": pt["c"], "isl": pt.get("isl"), "osl": pt.get("osl")}
                    if _valid_json(point_file(pt)):
                        rec = json.load(open(point_file(pt))); log.info("RESUME reuse %s", pt["name"])
                    else:
                        rec = H.bench_serve(f"{profile}_{prec}_{pt['name']}", md, _dataset_args(pt), pt["c"], pt["n"], meta,
                                            timeout=guard.remaining(CFG["bench_timeout"]))
                    row = H.summarize(rec)
                    row["gpu_extra"] = {k: v for k, v in rec["gpu"].items() if k in ("running_max", "waiting_max", "cpu_core_max_peak", "sm_clock_min", "power_mean")}
                    rep["rows"].append(row)
                    log.info("RESULT %-28s %8.1f tok/s  ttft %6.1f ms  tpot %5.2f ms  util %.0f%%  %s", row["tag"], row["out_tok_s"], row["ttft_mean"],
                             row["tpot_mean"] or -1, row["util_mean"] or -1, row["gpu_extra"])
            finally:
                stop_commit.set()
                if os.environ.get("FI_DEBUG"):                      # keep the whole server log (autotuner debug lines) for later reading
                    try:
                        import shutil
                        shutil.copy(srv.logpath, f"{H.RESULTS}/server_{prec}.log")
                    except Exception:
                        log.exception("server log copy failed")
                srv.stop()
    except Exception:
        rep["error"] = traceback.format_exc()
        rep["truncated"] = True
        log.error("run stopped:\n%s", rep["error"])
    finally:
        try:
            H.kill_all_vllm(timeout=30)
        except Exception:
            pass
        rep["same_number_flags"] = H.same_number_flags(rep["rows"])
        kvt = {p: (rep["kv"].get(p) or {}).get("kv_tokens") for p in order}
        rep["kv_equal_flag"] = bool(kvt.get("bf16") and kvt.get("bf16") == kvt.get("nvfp4"))
        by = {(r["model"], r["shape"]): r for r in rep["rows"]}
        ratios = []
        for (m, shape), r in by.items():
            if m == "nvfp4" and ("bf16", shape) in by:
                b = by[("bf16", shape)]
                ratios.append({"tag": r["tag"].replace("_nvfp4_", "_"), "tok_s_ratio": r["out_tok_s"] / b["out_tok_s"],
                               "ttft_ratio_bf16_over_nvfp4": b["ttft_mean"] / r["ttft_mean"] if r["ttft_mean"] else None,
                               "tok_s_bf16": b["out_tok_s"], "tok_s_nvfp4": r["out_tok_s"]})
        rep["ratios"] = sorted(ratios, key=lambda x: x["tag"])
        for x in rep["ratios"]:
            log.info("RATIO %-28s nvfp4/bf16 = %.2f  (bf16 %.1f, nvfp4 %.1f tok/s)", x["tag"], x["tok_s_ratio"], x["tok_s_bf16"], x["tok_s_nvfp4"])
        obs = next((x["tok_s_ratio"] for x in rep["ratios"] if x["tag"].endswith("A_c1")), None)
        rep["amdahl"] = _amdahl((rep["eager"].get("bf16") or {}).get("profile"), (rep["eager"].get("nvfp4") or {}).get("profile"), obs)
        rep["cost"] = guard.report()
        rep["cost_usd_ceiling"] = guard.elapsed() * PRICE_PER_S[CFG["price"]]
        log.info("COST %s | flags=%s kv_equal=%s", rep["cost"], rep["same_number_flags"], rep["kv_equal_flag"])
        json.dump(rep, open(f"{H.RESULTS}/{profile}_summary.json", "w"), indent=1, default=str)
        for v in (rvol, cvol):
            try:
                v.commit()
            except Exception:
                log.exception("final commit failed")
    return rep


@app.function(image=build_image({"NVFP4_PROFILE": PROFILE, "NVFP4_TUNE_MIN": os.environ.get("NVFP4_TUNE_MIN", "40"), "NVFP4_RESUME_RUN": os.environ.get("NVFP4_RESUME_RUN", ""), "FI_DEBUG": os.environ.get("FI_DEBUG", ""), **BENCH_ENV}), gpu=CFG["gpu"], volumes={"/weights": wvol, "/results": rvol, "/cache": cvol}, timeout=int(CFG["max_s"] * 1.1),
              scaledown_window=2, max_containers=1, retries=0, cpu=CFG["cpu"])
def run(profile: str, run_id: str) -> dict:
    return _run(profile, run_id)


@app.local_entrypoint()
def main():
    """spawn(), not remote(): the run lives entirely on Modal's side. A remote() call is cancelled when this client loses its connection
    (that cut the first L4 smoke run short). Poll the volume instead: debug_<profile>.log and <profile>_summary.json."""
    run_id = os.environ.get('NVFP4_RESUME_RUN') or time.strftime('%m%d_%H%M%S')   # NVFP4_RESUME_RUN=<run id>: continue that run's folder
    fc = run.spawn(PROFILE, run_id)
    print(f"spawned {PROFILE} run {run_id}: call id {fc.object_id}")
    print(f"watch:  modal volume get {RESULTS_VOL_NAME} debug_{PROFILE}.log . --force ; summary: {PROFILE}_{run_id}/{PROFILE}_summary.json")
