"""Auto-imported by every python process in the image via fi_persist.pth in site-packages (Modal ships its own /pkg/sitecustomize.py that shadows any other sitecustomize). Makes FlashInfer autotune results survive a killed run.

vLLM 0.34 + FlashInfer 0.7.3 managed (v2) store did NOT write anything to disk while tuning (measured: 0 entries after 40 min, 8 of ~27 passes),
and the legacy (v1) path writes the cache only after ALL tuning is done. Here: force the legacy path, load a partial file at start (every
(runner, tactic) already in it is a cache hit, so FlashInfer skips profiling it), and save the in-memory winners every 15 s (official
AutoTuner.save_configs, atomic rename). At the end vLLM itself writes the complete cache -> the next start skips tuning altogether.
"""
import os
import sys
import threading
import time

_D = os.environ.get("FI_PERSIST_DIR")


def _log(msg):
    sys.stderr.write(f"[fi_persist pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


def _worker():
    partial = os.path.join(_D, "partial_configs.json")
    patched = loaded = dbg = False
    tuner = None
    last_save = 0.0
    last_hb = 0.0
    while True:
        time.sleep(0.5)
        try:
            m = sys.modules
            if not patched:
                mod = m.get("vllm.utils.flashinfer")
                if mod is not None and hasattr(mod, "has_flashinfer_autotune_v2"):
                    mod.has_flashinfer_autotune_v2 = lambda: False     # use_flashinfer_autotune_v2() imports it at call time
                    patched = True
                    _log("forced legacy (v1) autotune cache path")
            if os.environ.get("FI_DEBUG") and not dbg and "flashinfer.jit.core" in m:
                import logging
                lg = logging.getLogger("flashinfer.jit")
                lg.setLevel(logging.DEBUG)
                for h in lg.handlers:
                    h.setLevel(logging.DEBUG)
                dbg = True
                _log("FlashInfer logger set to DEBUG (tactic failures will be visible)")
            if tuner is None:
                at = m.get("flashinfer.autotuner")
                if at is not None and hasattr(at, "AutoTuner") and hasattr(at.AutoTuner, "get"):
                    tuner = at.AutoTuner.get()
                    os.makedirs(_D, exist_ok=True)
            if tuner is not None and not loaded:
                loaded = True
                if os.path.exists(partial):
                    ok = tuner.load_configs(partial)
                    _log(f"loaded partial autotune configs from {partial} ({os.path.getsize(partial)} bytes): ok={ok}")
                else:
                    _log("no partial autotune configs yet")
            if tuner is not None and loaded and time.time() - last_hb > 20:
                last_hb = time.time()
                free = tuner._lock.acquire(False)
                if free:
                    tuner._lock.release()
                _log(f"hb dirty={getattr(tuner, '_dirty', '?')} seq={getattr(tuner, '_dirty_seq', '?')} "
                     f"cache={len(getattr(tuner, 'profiling_cache', {}))} winners={len(tuner._winner_cache())} lock_free={free} tid={id(tuner)}")
            if tuner is not None and loaded and time.time() - last_save > 15 and getattr(tuner, "_dirty", False):
                last_save = time.time()
                tmp = partial + f".tmp{os.getpid()}"
                tuner.save_configs(tmp)
                os.replace(tmp, partial)
                _log(f"saved partial autotune configs: {os.path.getsize(partial)} bytes")
        except Exception as e:                                           # never break the host process
            import traceback
            _log(f"error: {type(e).__name__}: {e} {traceback.format_exc()[-400:]}")
            time.sleep(5)


if _D:
    threading.Thread(target=_worker, daemon=True, name="fi_persist").start()
