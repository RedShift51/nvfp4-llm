"""Measurement harness, imported inside the GPU container. Same code runs on L4 (stage 1), RTX PRO 6000 (2), B200 (3).
Everything that can fail silently fails loudly here. Each run is written to its own JSON immediately."""
import glob
import gzip
import json
import os
import re
import signal
import subprocess
import threading
import time
import urllib.request

import logging

PORT = 8000
RESULTS = "/results"
log = logging.getLogger("nvfp4")


def setup_logging(stage, commit=None):
    """Sidecar debug log on the results volume: survives a crash. Call commit() (volume.commit) at key points."""
    os.makedirs(RESULTS, exist_ok=True)
    path = f"{RESULTS}/debug_{stage}.log"
    h = logging.FileHandler(path, mode="a")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.setLevel(logging.DEBUG); log.addHandler(h)
    sh_ = logging.StreamHandler(); sh_.setFormatter(h.formatter); log.addHandler(sh_)
    log.commit = commit or (lambda: None)
    def _loop():                      # push the sidecar log to the volume every 20 s so it can be read while the run is alive
        while True:
            time.sleep(20)
            try:
                log.commit()
            except Exception:
                pass
    threading.Thread(target=_loop, daemon=True).start()
    return path
SERVER_FLAGS = {  # identical for every precision; a flag missing from this vllm version is recorded in discrepancies
    "--max-model-len": "8192", "--gpu-memory-utilization": "0.85", "--kv-cache-dtype": "auto",
    "--max-num-seqs": "256", "--seed": "0", "--disable-log-requests": None,
}


def sh(cmd, timeout=120, quiet=False):
    # own process group: on timeout kill the whole group (subprocess.run would leave grandchildren holding the pipe -> hang)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                         start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
        try:
            p.communicate(timeout=10)
        except Exception:
            pass
        raise subprocess.TimeoutExpired(cmd, timeout)
    out = (out or "").strip()
    if not quiet:
        log.debug("sh rc=%s: %s\n%s", p.returncode, cmd[:400], out[-1500:])
    return out


def env_snapshot(expect_cap=None):
    import torch
    cap = torch.cuda.get_device_capability()
    snap = {
        "nvidia_smi_q": sh('nvidia-smi -q | grep -E "Product Name|Driver Version|VBIOS"'),
        "torch": f"{torch.__version__} cuda {torch.version.cuda}",
        "capability": list(cap),
        "vllm": sh("pip show vllm | grep -i '^version'"),
        "pip_subset": sh('pip list 2>/dev/null | grep -iE "flashinfer|cutlass|modelopt|compressed-tensors|transformers"'),
        "clocks_power": sh("nvidia-smi --query-gpu=clocks.max.sm,power.limit --format=csv"),
    }
    if expect_cap is not None:
        assert tuple(cap) == tuple(expect_cap), f"capability {cap} != expected {expect_cap}: wrong GPU, stop"
    return snap


class GpuSampler(threading.Thread):
    """Background sampling at 1 Hz for the H2d check (is the GPU really the bottleneck?):
    GPU util / SM clock / power / mem from nvidia-smi, busiest CPU core (client saturation), and vllm's own
    running/waiting request counts from /metrics (queueing = KV-limited, not compute-limited)."""
    def __init__(self):
        super().__init__(daemon=True); self.rows = []; self.running = []; self.waiting = []; self.cpu_max = []
        self._halt = threading.Event()

    def _metrics(self):
        try:
            txt = urllib.request.urlopen(f"http://localhost:{PORT}/metrics", timeout=1.5).read().decode()
        except Exception:
            return
        for name, dst in (("vllm:num_requests_running", self.running), ("vllm:num_requests_waiting", self.waiting)):
            m = re.search(r"^" + re.escape(name) + r"(?:\{[^}]*\})?\s+([\d.eE+-]+)", txt, re.M)
            if m:
                dst.append(float(m.group(1)))

    def run(self):
        try:
            import psutil
            psutil.cpu_percent(percpu=True)
        except Exception:
            psutil = None
        q = "utilization.gpu,clocks.current.sm,power.draw,memory.used"
        while not self._halt.is_set():
            o = sh(f"nvidia-smi --query-gpu={q} --format=csv,noheader,nounits", quiet=True)
            try:
                u, c, p, m = [float(x) for x in o.split(",")]
                self.rows.append((time.time(), u, c, p, m))
            except ValueError:
                pass
            if psutil:
                try:
                    self.cpu_max.append(max(psutil.cpu_percent(percpu=True)))
                except Exception:
                    pass
            self._metrics()
            self._halt.wait(1.0)

    def stop(self):
        self._halt.set(); self.join(timeout=5)
        if not self.rows:
            return {}
        n = len(self.rows)
        avg = lambda i: sum(r[i] for r in self.rows) / n
        out = {"samples": n, "util_mean": avg(1), "util_min": min(r[1] for r in self.rows),
               "sm_clock_mean": avg(2), "sm_clock_min": min(r[2] for r in self.rows), "power_mean": avg(3)}
        if self.running:
            out.update(running_max=max(self.running), running_mean=sum(self.running) / len(self.running),
                       waiting_max=max(self.waiting or [0]), waiting_mean=sum(self.waiting or [0]) / max(len(self.waiting), 1))
        if self.cpu_max:
            out.update(cpu_core_max_mean=sum(self.cpu_max) / len(self.cpu_max), cpu_core_max_peak=max(self.cpu_max))
        return out


class Server:
    def __init__(self, model_dir, name, extra_env=None, extra_args="", logdir="/tmp"):
        self.model_dir, self.name, self.logpath = model_dir, name, f"{logdir}/server_{name}.log"
        help_txt = sh("vllm serve --help=all 2>&1 || vllm serve --help 2>&1", timeout=180)
        flags, self.dropped = [], []
        for k, v in SERVER_FLAGS.items():
            if k in help_txt or k.replace("--", "--no-") in help_txt:
                flags.append(k if v is None else f"{k} {v}")
            else:
                self.dropped.append(k)
        cmd = f"vllm serve {model_dir} --served-model-name m --port {PORT} {' '.join(flags)} {extra_args}"
        self.cmd = cmd
        if port_alive():
            raise RuntimeError("port 8000 already served by another process before start: refusing (would measure the old server)")
        env = {**os.environ, **(extra_env or {})}
        self.log = open(self.logpath, "w")
        self.p = subprocess.Popen(cmd, shell=True, stdout=self.log, stderr=subprocess.STDOUT, env=env)

    def _progress(self):
        """One short line of the server log (carriage-return progress bars collapsed) so the sidecar shows what startup is doing."""
        try:
            with open(self.logpath, "rb") as f:
                f.seek(0, 2); f.seek(max(0, f.tell() - 3000))
                last = f.read().decode(errors="replace").replace("\r", "\n").strip().splitlines()
            return (last[-1] if last else "")[:200]
        except Exception:
            return ""

    def wait_ready(self, timeout=900):
        t0 = time.time()
        last_log = 0.0
        while time.time() - t0 < timeout:
            if time.time() - last_log > 30:
                last_log = time.time()
                log.info("waiting for %s server (%.0fs): %s", self.name, time.time() - t0, self._progress())
            if self.p.poll() is not None:
                raise RuntimeError(f"server exited early, rc={self.p.returncode}\n" + self.tail(60))
            root = None
            try:
                if urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=2).status == 200:
                    root = json.load(urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=5))["data"][0].get("root", "")
            except Exception:
                time.sleep(2)
            if root is not None:   # outside the try: a mismatch must fail loudly, not be retried until timeout
                if self.model_dir.rstrip("/") != root.rstrip("/"):
                    raise RuntimeError(f"server answers for {root!r}, expected {self.model_dir!r}: wrong server on port {PORT}")
                return time.time() - t0
        raise TimeoutError("server not ready\n" + self.tail(60))

    def tail(self, n=40):
        return sh(f"tail -n {n} {self.logpath}")

    def startup_facts(self):
        txt = open(self.logpath, errors="replace").read()
        pick = lambda pat: [l.strip()[:300] for l in txt.splitlines() if re.search(pat, l, re.I)][:12]
        kv = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt)
        blocks = re.findall(r"(?:num_gpu_blocks|# GPU blocks)[=:\s]+(\d+)", txt)
        conc = re.findall(r"Maximum concurrency for [\d,]+ tokens per request:\s*([\d.]+)x", txt)
        return {"quant_lines": pick(r"quantiz|nvfp4|fp4|compressed.tensors|modelopt|marlin|cutlass"),
                "backend_lines": pick(r"backend|flashinfer|flash.attn|attention"),
                "kv_tokens": int(kv[0].replace(",", "")) if kv else None,
                "kv_blocks": int(blocks[0]) if blocks else None,
                "max_concurrency_at_len": float(conc[0]) if conc else None}

    def assert_precision(self, precision, native_fp4):
        """Loud check of what vllm really selected. precision: 'bf16' | 'nvfp4'. native_fp4: True on Blackwell (sm_100/sm_120), False on L4."""
        txt = open(self.logpath, errors="replace").read()
        marlin = bool(re.search(r"Marlin\w*Fp4|Marlin kernel|Weight-only FP4", txt, re.I))
        fp4_kernel = re.findall(r"Using (\w*(?:Fp4|FP4|NvFp4)\w*) (?:for|kernel)[^\n]*", txt)
        facts = {"precision": precision, "marlin_fallback": marlin, "fp4_kernel_lines": fp4_kernel[:3]}
        log.info("precision check: %s", facts)
        if precision == "nvfp4":
            if not re.search(r"nvfp4|fp4", txt, re.I):
                raise AssertionError(f"nvfp4 requested but the startup log never mentions fp4: {facts}")
            if native_fp4 and marlin:
                raise AssertionError(f"native FP4 expected (Blackwell) but vllm fell back to Marlin weight-only: {facts}")
            if native_fp4 and not fp4_kernel:   # not fatal: the kernel's log wording is a guess; the profile gate is the hard check
                log.warning("native FP4 expected but no 'Using ...Fp4... kernel' line found in the log: %s", facts)
                facts["warning"] = "no fp4 kernel line in log"
        else:
            if re.search(r"fp4|nvfp4|compressed.tensors", txt.split("non-default args")[-1][:3000], re.I):
                raise AssertionError(f"bf16 requested but the log shows a quantization scheme: {facts}")
        return facts

    def stop(self):
        kill_all_vllm()


def port_alive():
    try:
        return urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=2).status == 200
    except Exception:
        return False


def _vllm_procs(pattern=r"vllm|EngineCore|VLLM"):
    """All live processes (except us) whose name/cmdline looks like vllm. Uses psutil: the slim image has NO pkill."""
    import psutil
    me = {os.getpid(), os.getppid()}
    out = []
    for pr in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if pr.info["pid"] in me:
                continue
            txt = (pr.info["name"] or "") + " " + " ".join(pr.info["cmdline"] or [])
            if re.search(pattern, txt) and "bench_main" not in txt and "modal" not in txt.lower():
                out.append(pr)
        except Exception:
            pass
    return out


def kill_procs(pattern, sig_first=signal.SIGINT, wait=6):
    import psutil
    procs = _vllm_procs(pattern)
    log.info("kill_procs(%s): %s", pattern, [(p.pid, (p.info["name"] or "")[:30]) for p in procs])
    for p in procs:
        try:
            p.send_signal(sig_first)
        except Exception:
            pass
    psutil.wait_procs(procs, timeout=wait)
    for p in _vllm_procs(pattern):
        try:
            p.kill()
        except Exception:
            pass
    return len(procs)


def kill_all_vllm(timeout=90):
    """SIGINT, then SIGKILL, for the API server AND its EngineCore children; wait until the port is closed and GPU memory is freed."""
    kill_procs(r"vllm|EngineCore|VLLM")
    t0 = time.time()
    while time.time() - t0 < timeout:
        used = (sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", quiet=True).split() or ["nan"])[0]
        try:
            used_ok = float(used) < 600
        except ValueError:
            used_ok = False
        if not port_alive() and used_ok:
            log.info("vllm killed, port free, gpu mem %s MiB (%.0fs)", used, time.time() - t0)
            return
        time.sleep(2)
    left = [(p.pid, (p.info["name"] or "")[:30]) for p in _vllm_procs()]
    raise RuntimeError(f"could not free port/GPU after killing vllm (still alive: {left}): refusing to start the next server (would measure the old one)")


def chat(prompt, max_tokens=64):
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                       "seed": 0, "max_tokens": max_tokens,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://localhost:{PORT}/v1/chat/completions", body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]


def bench_help():
    return sh("vllm bench serve --help=all 2>&1 | head -400", timeout=120)


def bench_serve(tag, model_dir, dataset_args, conc, num_prompts, meta, sharegpt_path=None, extra="", timeout=240):
    """One `vllm bench serve` run -> JSON in /results (written immediately). Returns the parsed dict."""
    os.makedirs(RESULTS, exist_ok=True)
    out = f"{RESULTS}/{tag}.json"
    raw = f"/tmp/{tag}.raw.json"
    cmd = (f"vllm bench serve --backend openai-chat --base-url http://localhost:{PORT} --endpoint /v1/chat/completions "
           f"--model m --tokenizer {model_dir} --max-concurrency {conc} --num-prompts {num_prompts} --seed 0 "
           f"--save-result --save-detailed --result-filename {raw} {dataset_args} {extra}")
    is_random = "--dataset-name random" in dataset_args
    if is_random and "--ignore-eos" not in extra:
        extra = f"{extra} --ignore-eos".strip()   # fixed OSL: without it the model may stop early and the shape is not what we claim
        cmd += " --ignore-eos"
    if os.path.exists(raw):
        os.remove(raw)                 # never parse a stale result from an earlier run
    root = json.load(urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=10))["data"][0].get("root", "")
    if root.rstrip("/") != model_dir.rstrip("/"):
        raise RuntimeError(f"bench {tag}: server on port {PORT} serves {root!r}, expected {model_dir!r}")
    import torch
    capability = list(torch.cuda.get_device_capability())
    samp = GpuSampler(); samp.start()
    t0 = time.time()
    try:
        log = sh(cmd, timeout=timeout)
    except subprocess.TimeoutExpired:
        samp.stop()
        kill_procs(r"vllm bench", signal.SIGKILL, wait=2)
        raise RuntimeError(f"bench hung > {timeout}s, killed: {cmd}")
    wall = time.time() - t0
    gpu = samp.stop()
    if not os.path.exists(raw):
        raise RuntimeError(f"bench produced no result file; cmd={cmd}\n{log[-3000:]}")
    r = json.load(open(raw))
    for k in ("generated_texts", "errors", "itls", "start_times", "prompts"):   # --save-detailed also stores texts/inter-token lists: far too big, not needed (keep ttfts, input_lens, output_lens)
        r.pop(k, None)
    rec = {"tag": tag, "meta": meta, "cmd": cmd, "wall_s": wall, "gpu": gpu, "result": r, "log_tail": log[-1500:],
           "capability": capability, "gpu_name": sh("nvidia-smi --query-gpu=name --format=csv,noheader"), "model_dir": model_dir}
    if r.get("completed") != num_prompts or r.get("failed"):
        json.dump(rec, open(out + ".invalid", "w"), indent=1)    # not out: bench_main reuses existing <tag>.json on restart
        raise RuntimeError(f"bench {tag}: completed={r.get('completed')} failed={r.get('failed')} of {num_prompts}; numbers invalid")
    m_osl = re.search(r"--random-output-len\s+(\d+)", dataset_args)
    if is_random and m_osl:
        want, got = num_prompts * int(m_osl.group(1)), r.get("total_output_tokens")
        rec["osl_check"] = {"expected_tokens": want, "got_tokens": got}
        if got is None or abs(got - want) > 0.02 * want:
            json.dump(rec, open(out + ".invalid", "w"), indent=1)
            raise RuntimeError(f"bench {tag}: output tokens {got} != expected {want} (+-2%): the shape is not what we claim")
    json.dump(rec, open(out, "w"), indent=1)
    return rec


def summarize(rec):
    r = rec["result"]
    g = lambda *ks: next((r[k] for k in ks if k in r), None)
    if g("output_throughput") is None or g("mean_ttft_ms") is None:
        raise RuntimeError(f"{rec['tag']}: result JSON lacks output_throughput/mean_ttft_ms; keys={sorted(r)[:40]}")
    return {"tag": rec["tag"], "model": rec["meta"].get("model"),
            "shape": json.dumps({k: v for k, v in rec["meta"].items() if k != "model"}, sort_keys=True), "out_tok_s": g("output_throughput"), "req_s": g("request_throughput"),
            "ttft_mean": g("mean_ttft_ms"), "ttft_p50": g("median_ttft_ms"), "ttft_p99": g("p99_ttft_ms"),
            "tpot_mean": g("mean_tpot_ms"), "completed": g("completed"), "failed": g("failed"),
            "max_conc_reported": g("max_concurrent_requests"), "util_mean": rec["gpu"].get("util_mean"),
            "sm_clock_min": rec["gpu"].get("sm_clock_min")}


def same_number_flags(rows, key="out_tok_s", tol=0.005):
    """Different configs with throughput within 0.5% -> flag: the variant probably did not apply."""
    flags = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a["tag"] != b["tag"] and a.get("model") != b.get("model") and a.get("shape") == b.get("shape") and a.get(key) and b.get(key) and abs(a[key] - b[key]) / max(a[key], b[key]) < tol:
                flags.append(f"{a['tag']} ~ {b['tag']} ({a[key]:.2f} vs {b[key]:.2f})")
    return flags


FP4_PAT = re.compile(r"fp4|e2m1|block_?scale|mxf4|nvf4", re.I)   # NOT sm100/sm120/cutlass: those also match plain BF16 GEMMs
MARLIN_PAT = re.compile(r"marlin", re.I)
CATS = [("attention", r"attn|attention|flash|fmha|paged|reshape_and_cache"),
        ("fp4_gemm", r"fp4|e2m1|block_?scale|mxf4|nvf4"),
        ("gemm_other", r"gemm|gemv|cutlass|cublas|nvjet|sm\d+_xmma|marlin|splitK|wgmma|ampere_|sm80_"),
        ("norm_act", r"rms|norm|silu|gelu|swiglu|act_and_mul|rotary|rope"),
        ("quant_dequant", r"quant|dequant|scale|cvt_|cast")]


def classify(name):
    for cat, pat in CATS:
        if re.search(pat, name, re.I):
            return cat
    return "other"


def profiler_arg(pdir):
    """vllm 0.34: the torch profiler is enabled by --profiler-config (VLLM_TORCH_PROFILER_DIR is gone)."""
    return "--profiler-config '" + json.dumps({"profiler": "torch", "torch_profiler_dir": pdir}) + "'"


def profile_one_request(pdir, prompt="Explain the Roofline model in three sentences.", n_tokens=48):
    """Needs the server started with profiler_arg(pdir). Returns top kernels + category shares + the FP4 verdict."""
    for f in glob.glob(f"{pdir}/*"):
        os.remove(f) if os.path.isfile(f) else None
    post = lambda p: urllib.request.urlopen(urllib.request.Request(f"http://localhost:{PORT}{p}", b"", method="POST"), timeout=600).read()
    post("/start_profile")
    chat(prompt, n_tokens)
    post("/stop_profile")
    for _ in range(60):  # trace files appear asynchronously
        files = glob.glob(f"{pdir}/**/*.json*", recursive=True)
        if files:
            break
        time.sleep(2)
    if files:                    # wait until the trace stops growing (export is asynchronous), max ~2 min
        last = -1
        for _ in range(60):
            cur = sum(os.path.getsize(x) for x in glob.glob(f"{pdir}/**/*.json*", recursive=True))
            if cur == last and cur > 0:
                break
            last = cur; time.sleep(2)
        files = glob.glob(f"{pdir}/**/*.json*", recursive=True)
    if not files:
        return {"error": "no trace files; profiler flag/env names differ in this vllm version", "dir_listing": sh(f"ls -la {pdir}")}
    f = max(files, key=os.path.getsize)
    op = gzip.open if f.endswith(".gz") else open
    tr = json.load(op(f, "rt"))
    dur = {}
    for e in tr.get("traceEvents", []):
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e:
            dur[e["name"]] = dur.get(e["name"], 0) + e["dur"]
    tot = sum(dur.values()) or 1
    top = sorted(dur.items(), key=lambda kv: -kv[1])[:25]
    cats = {}
    for n, d in dur.items():
        c = classify(n); cats[c] = cats.get(c, 0) + d
    fp4_time = sum(d for n, d in dur.items() if FP4_PAT.search(n)) / tot
    marlin_time = sum(d for n, d in dur.items() if MARLIN_PAT.search(n)) / tot
    return {"trace": f, "total_kernel_us": tot, "top": [{"name": n[:160], "share": d / tot, "us": d} for n, d in top],
            "category_share": {c: d / tot for c, d in sorted(cats.items(), key=lambda kv: -kv[1])},
            "fp4_pattern_share": fp4_time, "marlin_share": marlin_time,
            "fp4_path_confirmed": fp4_time > 0.2 and marlin_time < 0.05}
