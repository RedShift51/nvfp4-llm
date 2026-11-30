"""Stage 0: download weights + ShareGPT into a Modal Volume on a CPU container (no GPU cost).

Run:  modal run nvfp4/stage0_download.py                 # debug pair + ShareGPT only (a few GB, cents)
      modal run nvfp4/stage0_download.py --which all     # also the 32B pair (~65 GB BF16 + ~21 GB NVFP4)
"""
import json
import os
import time

import modal
from common import MODELS, SHAREGPT, VOL_NAME, model_dir

app = modal.App("nvfp4-b200-stage0")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True, version=2)
image = (modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==1.3.0", "hf-xet")
         .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
         .add_local_python_source("common"))


def _du(path):
    tot = n = 0
    for r, _d, fs in os.walk(path):
        for f in fs:
            tot += os.path.getsize(os.path.join(r, f)); n += 1
    return n, tot


@app.function(image=image, volumes={"/weights": vol}, cpu=8, memory=16384, timeout=45 * 60)
def download(keys: list) -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download
    out, t0 = {}, time.time()
    for k in keys:
        if k == "sharegpt":
            repo, fn = SHAREGPT
            tgt = "/weights/sharegpt"
            p = hf_hub_download(repo, fn, repo_type="dataset", local_dir=tgt)
            out[k] = {"path": p, "bytes": os.path.getsize(p)}
        else:
            repo, rev = MODELS[k]
            tgt = model_dir(k)
            snapshot_download(repo, revision=rev, local_dir=tgt, max_workers=16,
                              ignore_patterns=["*.msgpack", "*.h5", "original/*", "*.gguf"])
            n, b = _du(tgt)
            out[k] = {"repo": repo, "revision": rev, "path": tgt, "files": n, "GB": round(b / 1e9, 2)}
        vol.commit()                       # commit after each item: a later failure keeps earlier ones
        print(k, out[k], flush=True)
    out["_seconds"] = round(time.time() - t0, 1)
    return out


@app.local_entrypoint()
def main(which: str = "debug"):
    keys = {"debug": ["dbg_bf16", "dbg_nvfp4", "sharegpt"],
            "all": ["dbg_bf16", "dbg_nvfp4", "sharegpt", "nvfp4", "bf16"]}.get(which, which.split(","))
    print(json.dumps(download.remote(keys), indent=1))
