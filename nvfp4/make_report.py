"""Build a Markdown report from a bench_main.py summary JSON.   python nvfp4/make_report.py results/<profile>/<run>/<profile>_summary.json > REPORT.md
Every number in the report comes from the JSON; nothing is typed by hand."""
import json
import sys


def f(v, n=1, na="-"):
    return na if v is None or v <= 0 else f"{v:.{n}f}"   # <=0 = metric not defined (e.g. TPOT when OSL=1)


def main(path):
    r = json.load(open(path))
    env, cfg = r.get("env", {}), r.get("cfg", {})
    rows = {(x["model"], x["shape"]): x for x in r.get("rows", [])}
    out = []
    w = out.append
    w(f"# NVFP4 vs BF16: `{r['profile']}` run `{r.get('run_id')}`\n")
    w(f"- GPU: `{(env.get('nvidia_smi_q') or '').split('Product Name')[-1].split(':')[1].split(chr(10))[0].strip() if 'Product Name' in (env.get('nvidia_smi_q') or '') else '?'}`, "
      f"capability `{tuple(env.get('capability', []))}`, torch `{env.get('torch')}`, {env.get('vllm', '').strip()}")
    w(f"- stack: `{(env.get('pip_subset') or '').replace(chr(10), '; ')}`")
    w(f"- **{r.get('cost')}**  (restarts: {r.get('restarts', 0)}, truncated: {r.get('truncated')})")
    if r.get("error"):
        w(f"- **run stopped with an error:** `{r['error'].strip().splitlines()[-1][:200]}`")
    g = r.get("gate", {})
    w(f"\n## FP4 gate\n\n- FP4 kernels confirmed in the NVFP4 profile: **{g.get('fp4_path_confirmed')}** (required on this GPU: {g.get('required')})")
    for prec, e in r.get("eager", {}).items():
        p = e.get("profile") or {}
        pc = e.get("precision_check", {})
        w(f"- `{prec}`: marlin fallback `{pc.get('marlin_fallback')}`, FP4-kernel share `{f(p.get('fp4_pattern_share'), 3)}`, Marlin share `{f(p.get('marlin_share'), 3)}`; sanity answer: _{r.get('sanity', {}).get(prec)}_")
        for t in (p.get("top") or [])[:5]:
            w(f"    - {t['share']:.1%}  `{t['name'][:90]}`")
    w("\n## KV capacity\n\n| precision | KV tokens | max concurrency at 8192 |\n|---|---|---|")
    for prec, k in r.get("kv", {}).items():
        w(f"| {prec} | {k.get('kv_tokens')} | {k.get('max_concurrency_at_len')} |")
    w("\n## Throughput, NVFP4 / BF16 on the same shape\n")
    w("| point | BF16 tok/s | NVFP4 tok/s | **ratio** | TTFT mean BF16/NVFP4 ms | TTFT p99 BF16/NVFP4 ms | TPOT BF16/NVFP4 ms |\n|---|---|---|---|---|---|---|")
    for x in r.get("ratios", []):
        pt = x["tag"].split(f"{r['profile']}_")[-1]
        b = next((v for (m, s), v in rows.items() if m == "bf16" and v["tag"].endswith("_" + pt)), None)
        n = next((v for (m, s), v in rows.items() if m == "nvfp4" and v["tag"].endswith("_" + pt)), None)
        if b and n:
            w(f"| {pt} | {b['out_tok_s']:.1f} | {n['out_tok_s']:.1f} | **{x['tok_s_ratio']:.2f}** | {f(b['ttft_mean'])}/{f(n['ttft_mean'])} | {f(b['ttft_p99'])}/{f(n['ttft_p99'])} | {f(b['tpot_mean'], 2)}/{f(n['tpot_mean'], 2)} |")
    w("\n## Is the GPU the bottleneck? (H2d)\n\n"
      "`busiest core mean` is the mean over the run of the busiest CPU core (the honest number); `busiest core peak` is a single-sample maximum "
      "(usually one spike at the start of a bench) and says little. GPU stats are read from the per-point raw JSON when the summary row lacks them "
      "(rows of a resumed pass carry none).\n\n"
      "| run | GPU util % | running max | waiting max | busiest core mean % | busiest core peak % | min SM clock MHz |\n|---|---|---|---|---|---|---|")
    import os
    base = os.path.dirname(os.path.abspath(path))
    for x in sorted(r.get("rows", []), key=lambda x: x["tag"]):
        e = dict(x.get("gpu_extra") or {})
        try:
            raw = json.load(open(os.path.join(base, x["tag"] + ".json")))["gpu"]
        except Exception:
            raw = {}
        for k in ("running_max", "waiting_max", "cpu_core_max_peak", "sm_clock_min"):
            if e.get(k) is None:
                e[k] = raw.get(k)
        cmean = raw.get("cpu_core_max_mean")
        w(f"| {x['tag'].split(r['profile'] + '_')[-1]} ({x['model']}) | {f(x.get('util_mean'), 0)} | {e.get('running_max')} | {e.get('waiting_max')} | {f(cmean, 1)} | {f(e.get('cpu_core_max_peak'), 0)} | {f(e.get('sm_clock_min'), 0)} |")
    a = r.get("amdahl", {})
    w("\n## Amdahl ceiling\n")
    w(f"- linear (GEMM) share of BF16 kernel time p = **{f(a.get('p_linear_bf16'), 3)}**; ceiling with weights {f(a.get('s_mem'), 2)}x smaller: **{f(a.get('ceiling_s_mem'), 2)}x**; ceiling with infinitely fast linears: {f(a.get('ceiling_s_inf'), 2)}x")
    w(f"- kernel-time ratio BF16/NVFP4 (one request, batch 1): {f(a.get('kernel_time_ratio_bf16_over_nvfp4'), 2)}x; observed end-to-end at A_c1: {f(a.get('observed_ratio_used'), 2)}x")
    if a.get("WARNING"):
        w(f"- **WARNING: {a['WARNING']}**")
    w(f"\n## Detectors\n\n- same-number flags: `{r.get('same_number_flags')}`; equal KV capacity flag: `{r.get('kv_equal_flag')}`; flags dropped from `vllm serve`: `{r.get('dropped_flags')}`")
    w("\n## Deviations from the task file\n")
    for d in r.get("discrepancies", []):
        w(f"- {d}")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
