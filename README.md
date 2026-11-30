# nvfp4-llm: what NVFP4 really gives on B200 (sm_100)

Measurement harness for NVFP4 vs BF16 serving of Qwen3-32B under vLLM 0.34.0, run on Modal.
The experiment spec is in [docs/TASK.md](docs/TASK.md) (Russian).

Staged, to keep GPU spend low: weights on a CPU container -> debug on L4 -> harness validation on RTX PRO 6000 (sm_120) -> one clean pass on B200 (sm_100).

```
modal run nvfp4/stage0_download.py --which all           # weights + ShareGPT into a Modal Volume (CPU only)
NVFP4_PROFILE=l4_smoke modal run --detach nvfp4/bench_main.py   # Qwen3-0.6B, tiny grid, ~$0.2
NVFP4_PROFILE=rtx6000  modal run --detach nvfp4/bench_main.py   # ~$2
NVFP4_PROFILE=b200     modal run --detach nvfp4/bench_main.py   # ~$5
```

Guards that fail loudly: GPU capability assertion, FP4-kernel gate from a torch profile, port/GPU freed between servers,
served-model check before every bench, same-number detector, equal-KV detector, output-length check for synthetic runs,
per-run JSON written immediately, wall-time budget guard.

`results/stage1/` holds the L4 plumbing runs (Qwen3-0.6B). They only validate the harness: L4 has no FP4 tensor cores,
so vLLM falls back to Marlin weight-only FP4 there (the gate correctly reports "no native FP4").
