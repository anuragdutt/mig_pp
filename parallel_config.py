"""
Which models run on which GPU. Read by parallel_plan.py (plain Python, torch-free).

One lane per GPU; lanes run at the same time, a lane's models one after
another. Steps on the box:
  1. set MODEL_ROOT below, python3 download_models.py, create the MIG slices
  2. ./run_parallel.sh discover   -> paste its GPUS block below, set each lane's models
  3. ./run_parallel.sh check
  4. ./run_parallel.sh smoke, then ./run_parallel.sh start --detach
Layer limits are in layer_limits.py. Unknown keys are errors, so typos fail loudly.

This is a template for new sweeps. It does NOT reproduce the paper's measurement campaigns: their
split lists went past layer_limits.py's caps (e.g. most of S1's Qwen2.5-14B and Mistral-24B picks
are outside them). Those campaigns' configs are in the history (see results/README.md); the
measurements themselves are in oracle_v2/.
"""
import os

# Where download_models.py puts the weights (~129 GB for the four heavy models,
# ~57 GB more for the four 7B ones).
MODEL_ROOT = os.path.expanduser("~/models")

# path: local model dir, or an HF repo id already in the HF cache (never downloads).
# Optional per model: seq_len, max_new_tokens, max_runs, batch_mb_pairs, splits,
# layer_limits, min_last_rank_layers (these override SWEEP / layer_limits.py).
# On 40/20/10/10 every model runs all 14 batch pairs: the 40GB-box caps (13B at
# B8/B16, Qwen2.5-14B at B<=32) were for 20/10/5/5.
MODELS = {
    "vicuna_13b": dict(path=f"{MODEL_ROOT}/vicuna-13b-v1.5"),
    "llama_13b": dict(path=f"{MODEL_ROOT}/llama-2-13b-hf"),
    "qwen_14b": dict(path=f"{MODEL_ROOT}/Qwen2.5-14B"),
    "mistral_24b": dict(path=f"{MODEL_ROOT}/Mistral-Small-24B-Base-2501"),
    "llama_7b": dict(path=f"{MODEL_ROOT}/llama-2-7b-hf"),
    "mistral_7b": dict(path=f"{MODEL_ROOT}/Mistral-7B-Instruct-v0.3"),
    "qwen_7b": dict(path=f"{MODEL_ROOT}/Qwen2.5-7B"),
    "vicuna_7b": dict(path=f"{MODEL_ROOT}/vicuna-7b-v1.5"),
}

# One entry per GPU: one lane each, lanes run at the same time, a lane's models one after another.
# slice_gb and mig_uuids in RANK ORDER (largest slice first); `./run_parallel.sh discover` prints
# this block with the real UUIDs. models: MODELS keys (or dict(model=key, <overrides>)) run in
# order; [] = GPU unused.
# A100-SXM4-80GB: 3g.40gb + 2g.20gb + 1g.10gb + 1g.10gb per GPU.
GPUS = [
    dict(gpu=g, slice_gb=[40, 20, 10, 10], models=[m],
         mig_uuids=[f"PASTE-gpu{g}-rank{r}" for r in range(4)])
    for g, m in enumerate(["vicuna_13b", "llama_13b", "qwen_14b", "mistral_24b"])
]
# A100-PCIE-40GB (one GPU): 3g.20gb + 2g.10gb + 1g.5gb + 1g.5gb, the four 7B models in turn:
# GPUS = [dict(gpu=0, slice_gb=[20, 10, 5, 5], models=["vicuna_7b", "llama_7b", "mistral_7b", "qwen_7b"],
#              mig_uuids=[f"PASTE-gpu0-rank{r}" for r in range(4)])]

# The benchmark's own constants (benchmark_pipeline_microbatching.py).
SWEEP = dict(
    seq_len=64,
    max_new_tokens=512,
    max_runs=None,
    enforce_slice_ordering=True,
    # All 14 pairs. The 16/32-microbatch ones ((32, 2), (64, 4), (64, 2)) are
    # ~1/3 of a split's time on the current harness (46% on April's pre-ACK-fix
    # one, where (64, 2) overran the 1200 s join timeout and was logged "hang");
    # layer_limits.py's 40_20_10_10 split counts are sized for all 14.
    batch_mb_pairs=[
        (8, 4), (8, 2),
        (16, 8), (16, 4), (16, 2),
        (32, 16), (32, 8), (32, 4), (32, 2),
        (64, 32), (64, 16), (64, 8), (64, 4), (64, 2),
    ],
)

RUNNER = dict(
    base_port=29500,  # lane port = base_port + 10 * gpu
    # "nvml" (per MIG UUID, parallel-safe, no sudo) or "off". "dcgm" (dcgm_mem_monitor.py) is
    # legacy: GPU 0 only, not parallel-safe, and it mis-maps ranks; do not use it.
    mem_monitor="nvml",
    # Extra env for every job. MIG_LOG_LEVEL: "summary" = end-of-run transport summaries only
    # (T22-T29), "off" = no transport log; unset = per-microbatch INFO (GBs per sweep).
    # MIG_LOG_DEBUG=1 adds the per-microbatch T11/T14/T15 lines (debugging only).
    env={"MIG_LOG_LEVEL": "summary"},
    # Skip configs already measured: done_configs.py, built by
    # `python3 make_done.py <results dirs>` (rebuild it after every run).
    skip_done=False,
)
