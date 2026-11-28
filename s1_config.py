"""
run_parallel.sh config for the S runs (4 x A100-SXM4-80GB, MIG 40/20/10/10): one lane per GPU;
a lane runs the (model, pair) jobs the split module's LANE_JOBS gives it, in order (its home model,
then pairs moved over to balance the lanes), each job one pair with that pair's splits. Read by
parallel_plan.py (plain Python, torch-free); s_study.sh sets the env:
  S_SPLIT_MODULE  the stage's module (default s1_stageA_split_order): LANES, ALL[model][pair],
                  LANE_JOBS; a stage-B entry (model, pair, part) takes PARTS[part][model][pair]
  S_SMOKE=1       one job per lane at its first pair; Qwen-14B's smoke split puts 0 layers on the
                  last rank (head only), so the head-only path runs once on 80GB before stage B
MIG UUIDs come from `nvidia-smi -L` (MIG_PARALLEL_SMI_L: a saved copy, for the tests): each of the
4 GPUs must be an A100-SXM4-80GB holding exactly 3g.40gb + 2g.20gb + 1g.10gb + 1g.10gb, else loading
this file fails and nothing is launched.
"""
import importlib
import os

import parallel_plan

MODEL_ROOT = os.path.expanduser(os.environ.get("S1_MODEL_ROOT", "~/models"))
MODELS = {
    "vicuna_13b": dict(path=f"{MODEL_ROOT}/vicuna-13b-v1.5"),
    "llama_13b": dict(path=f"{MODEL_ROOT}/llama-2-13b-hf"),
    "qwen_14b": dict(path=f"{MODEL_ROOT}/Qwen2.5-14B"),
    "mistral_24b": dict(path=f"{MODEL_ROOT}/Mistral-Small-24B-Base-2501"),
}
SLICE_GB = [40, 20, 10, 10]
GPU_NAME = "A100-SXM4-80GB"  # the paper's second card; an 80GB PCIe card has the same slice sizes
PROFILES = ["3g.40gb", "2g.20gb", "1g.10gb", "1g.10gb"]
# Qwen-14B may put 0 layers on the last rank (user, 2026-11-28); every other model >= 1.
HEAD_ONLY = {"qwen_14b"}

_module = importlib.import_module(os.environ.get("S_SPLIT_MODULE", "s1_stageA_split_order"))
S1_LANES = list(_module.LANES)
_smoke = os.environ.get("S_SMOKE") == "1"


def _uuids():
    """[[rank-ordered MIG UUIDs] per GPU 0-3] from nvidia-smi -L; raises unless 40/20/10/10 x 4."""
    text = parallel_plan._smi(["-L"], os.environ.get("MIG_PARALLEL_SMI_L"))
    if text is None:
        raise RuntimeError("nvidia-smi -L failed: no MIG inventory")
    gpus = {g["index"]: g for g in parallel_plan.parse_nvidia_smi_l(text)}
    out = []
    for i in range(len(S1_LANES)):
        g = gpus.get(i, {"name": "missing", "migs": []})
        if GPU_NAME not in g["name"]:
            raise RuntimeError(f"GPU {i}: {g['name']}, want an {GPU_NAME}")
        migs = sorted(g["migs"], key=lambda m: -(m["gb"] or 0))  # stable: 10gb in device order
        if [m["profile"] for m in migs] != PROFILES:
            raise RuntimeError(f"GPU {i}: MIG slices {[m['profile'] for m in migs]}, want {' '.join(PROFILES)} "
                               "(sudo nvidia-smi mig -i N -cgi 9,14,19,19 -C)")
        out.append([m["uuid"] for m in migs])
    return out


def _jobs(gpu):
    jobs = []
    for entry in _module.LANE_JOBS[gpu]:
        model, pair = entry[0], tuple(entry[1])
        splits = _module.PARTS[entry[2]][model][pair] if len(entry) == 3 else _module.ALL[model][pair]
        job = dict(model=model, batch_mb_pairs=[list(pair)], splits=[list(s) for s in splits])
        if model in HEAD_ONLY:
            job["min_last_rank_layers"] = 0
            if _smoke:  # the planner's smoke split = the front-loaded one: [30, 10, 8, 0]
                job["layer_limits"] = [30, 10, 8, 9]
        jobs.append(job)
    return jobs[:1] if _smoke else jobs


GPUS = [dict(gpu=i, slice_gb=SLICE_GB, mig_uuids=u, models=_jobs(i)) for i, u in enumerate(_uuids())]

SWEEP = dict(seq_len=64, max_new_tokens=512, max_runs=None, enforce_slice_ordering=True)

RUNNER = dict(
    base_port=29500,  # lane port = base_port + 10 * gpu
    mem_monitor="nvml",
    # Main condition: 1 thread per rank (s_study.sh exports it too and checks torch takes it).
    env={"MIG_LOG_LEVEL": "summary", "OMP_NUM_THREADS": "1"},
    skip_done=False,
)
