"""TTFT under load: ShareGPT C=64/128/256, run 1203_112853 (main, means only) + 1203_150545_load (2 repeats, per-request TTFTs).
Usage (from results/rtx6000): python3 -I ../../nvfp4/analyze_load.py > 1203_150545_load/ANALYSIS.md"""
import json, statistics as st

def pct(v, p):
    v = sorted(v); k = (len(v) - 1) * p / 100; i = int(k); j = min(i + 1, len(v) - 1); return v[i] + (v[j] - v[i]) * (k - i)

def rec(path):
    return json.load(open(path))

S, T, W = {}, {}, {}
for c in (64, 128, 256):
    for prec in ("bf16", "nvfp4"):
        m = rec(f"1203_112853/rtx6000_{prec}_sharegpt_c{c}.json")
        T[(c, prec)] = [m["result"]["output_throughput"]]; S[(c, prec)] = [m["result"]["mean_ttft_ms"]]; W[(c, prec)] = [m["gpu"].get("waiting_max")]
        for k in (2, 3):
            d = rec(f"1203_150545_load/rtx6000_load_{prec}_sharegpt_c{c}_r{k}.json"); r = d["result"]
            t = [x * 1000 for x in r["ttfts"]]            # ttfts are seconds in vLLM's result JSON
            assert abs(st.mean(t) - r["mean_ttft_ms"]) < 0.02 * r["mean_ttft_ms"] + 1
            T[(c, prec)].append(r["output_throughput"]); S[(c, prec)].append(r["mean_ttft_ms"]); W[(c, prec)].append(d["gpu"].get("waiting_max"))
            S[(c, prec, k)] = t

print("# TTFT under load, ShareGPT, Qwen3-32B, RTX PRO 6000\n")
print("Three measurements per point and precision: main run (mean only), repeats r2, r3 (per-request TTFTs, n=512 / 1000 requests).\n")
print("## Throughput and mean TTFT (main, r2, r3)\n\n| C | precision | tok/s | mean TTFT, ms | waiting_max |\n|---|---|---|---|---|")
for c in (64, 128, 256):
    for prec in ("bf16", "nvfp4"):
        print(f"| {c} | {prec} | {', '.join(f'{x:.0f}' for x in T[(c, prec)])} | {', '.join(f'{x:.0f}' for x in S[(c, prec)][:3])} | {', '.join(str(int(x)) for x in W[(c, prec)])} |")
print("\n## Per-request TTFT in the repeats, ms\n\n| C | precision | run | mean | median | p90 | p99 | max |\n|---|---|---|---|---|---|---|---|")
for c in (64, 128, 256):
    for prec in ("bf16", "nvfp4"):
        for k in (2, 3):
            t = S[(c, prec, k)]
            print(f"| {c} | {prec} | r{k} | {st.mean(t):.0f} | {st.median(t):.0f} | {pct(t,90):.0f} | {pct(t,99):.0f} | {max(t):.0f} |")
print("\n## BF16 / NVFP4 ratio, r2 and r3\n\n| C | tok/s NVFP4/BF16 (main, r2, r3) | mean TTFT | median TTFT | p99 TTFT |\n|---|---|---|---|---|")
for c in (64, 128, 256):
    tr = [round(n / b, 2) for b, n in zip(T[(c, "bf16")], T[(c, "nvfp4")])]
    f = lambda g: [round(g(S[(c, 'bf16', k)]) / g(S[(c, 'nvfp4', k)]), 1) for k in (2, 3)]
    mr = [round(b / n, 1) for b, n in zip(S[(c, "bf16")][:3], S[(c, "nvfp4")][:3])]
    print(f"| {c} | {tr} | main/r2/r3 {mr} | {f(st.median)} | {f(lambda v: pct(v,99))} |")
