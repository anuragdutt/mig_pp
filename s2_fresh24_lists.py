"""Writes s2_fresh24_split_order.py: run 1 of S2, the 24 fresh pairs of SCORING.md ("S2 v1.1", "S2 v1.2")
for all 4 S models (6 pairs each: batch 24 / 48, never measured on any box). Run on the Mac, before run 1.

Per pair: the pick of every version (v1, control 1, control 2, v1.1, v1.2) and of the GPipe v1 ILP, the
one-layer moves and the rank 2 <-> 3 swap of v1's pick, and memory 4:2:1:1. Every pick is computed on the
probe set of the GPU the pair runs on. The moves of the other versions' picks run in run 2, so run 1 ends
before the night handoff. Never reads a benchmark latency except to size the lanes.

    PYTHONPATH=<pulplib> .venv/bin/python s2_fresh24_lists.py
"""
import glob
import importlib
import os
import pprint
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "mig_pp", "milp"), HERE]
import gpipe_placement as gp  # noqa: E402
import graph_placement as g  # noqa: E402
import memory_limits as ml  # noqa: E402
import probe_constants  # noqa: E402
import s1_freeze  # noqa: E402
import s2_combined_lists as combined  # noqa: E402
import s2_lists  # noqa: E402
import s2_picks  # noqa: E402

GB = [40, 20, 10, 10]
# (model, pair) -> GPU as pre-registered: each model on its S1 GPU, two Mistral pairs moved to balance
HOME = {"vicuna_13b": 0, "llama_13b": 1, "qwen_14b": 2, "mistral_24b": 3}
MOVED = {("mistral_24b", (24, 2)): 0, ("mistral_24b", (48, 16)): 1}
V1 = {  # SCORING.md's frozen table; recomputed below and checked against it
    "vicuna_13b": {(24, 8): [26, 11, 2, 1], (48, 16): [25, 12, 2, 1], (24, 4): [22, 11, 4, 3],
                   (48, 8): [22, 11, 4, 3], (24, 2): [20, 11, 5, 4], (48, 4): [20, 11, 5, 4]},
    "llama_13b": {(24, 8): [26, 11, 2, 1], (48, 16): [25, 12, 2, 1], (24, 4): [22, 11, 4, 3],
                  (48, 8): [22, 11, 4, 3], (24, 2): [20, 11, 5, 4], (48, 4): [20, 11, 5, 4]},
    "qwen_14b": {p: list(s) for p, s in s2_lists.V1.items()},
    "mistral_24b": {(24, 8): [24, 12, 3, 1], (48, 16): [23, 13, 3, 1], (24, 4): [21, 12, 5, 2],
                    (48, 8): [21, 12, 5, 2], (24, 2): [19, 11, 6, 4], (48, 4): [19, 11, 6, 4]},
}


def main():
    CONFIG = dict(
        s2="~/Desktop/AP/logs/s2_launch",  # export: probes_s1_gpu0..3 and the launch run
        s1_runs="~/Desktop/AP/logs",  # sizes the lanes only
        out=os.path.join(HERE, "s2_fresh24_split_order.py"),
        later=[("mistral_24b", (24, 2))],  # left to run 2, which runs it first on GPU 0 (picks are written now)
    )
    c = CONFIG
    root = os.path.expanduser(c["s2"])
    run, = glob.glob(os.path.join(root, "runs", "*"))
    s2 = [probe_constants.from_probes(f"{root}/probes_s1_gpu{i}", expect_slices=probe_constants.SXM4_SLICES)
          for i in range(4)]
    s1 = [probe_constants.load(os.path.join(HERE, "mig_pp", "milp", "probe_sets", f"mig-s-1-gpu{i}.json"))
          for i in range(4)]
    launch = [s2_picks.launch_from_run(run, i)[0] for i in range(4)]
    medians = combined.read_medians(c["s1_runs"])

    all_splits, picks, lanes = {}, {}, [[] for _ in range(4)]
    hours = [0.0] * 4
    for model, home in HOME.items():
        mm = ml.MemoryModel(ml.REFERENCE_SHAPES[model], s2_lists.SEQ_LEN, s2_lists.MAX_NEW)
        layers = ml.REFERENCE_SHAPES[model]["L"]

        def fits(s, pair):
            return len(s) == 4 and sum(s) == layers and min(s) >= 1 and not mm.oom_ranks(list(s), *pair, GB)

        for pair in s2_lists.PAIRS:
            gpu = MOVED.get((model, pair), home)
            key = f"{pair[0]},{pair[1]}"
            cfg = s1_freeze.config_for(s1[gpu], model, "v1")
            p = {"v1": [int(x) for x in g.optimize_placement(cfg, *pair)[0]]}
            if p["v1"] != V1[model][pair]:
                raise SystemExit(f"{model} {pair} GPU {gpu}: v1 gives {p['v1']}, SCORING.md froze {V1[model][pair]}")
            for name, (divisor, keep) in s2_picks.VERSIONS.items():
                p[name] = s2_picks.picks_for(s2_picks.regap(s2[gpu], divisor, keep), model, [pair])[key]
            v12 = s2_picks.regap(s2[gpu], "kernels", None)
            v12["launch_us"] = launch[gpu]
            p["v12"] = s2_picks.picks_for(v12, model, [pair], gap_mode="queued")[key]
            p["gpipe"] = [int(x) for x in gp.optimize_placement(cfg, *pair)[0]]
            bad = {n: s for n, s in p.items() if not fits(s, pair)}
            if bad:
                raise SystemExit(f"{model} {pair}: picks outside the space: {bad}")
            picks.setdefault(model, {})[pair] = p
            moves = [list(s) for s in s2_lists.neighbours(p["v1"])] + [[layers * w // 8 for w in (4, 2, 1, 1)]]
            splits = []
            for s in list(p.values()) + [m for m in moves if fits(m, pair)]:
                if s not in splits:
                    splits.append(s)
            if (model, pair) in c["later"]:
                continue
            all_splits.setdefault(model, {})[pair] = splits
            h = len(splits) * (combined.estimate_s(model, pair, medians) + combined.OVERHEAD_S[model]) / 3600
            lanes[gpu].append(((model, pair), h))
            hours[gpu] += h
            print(f"GPU {gpu} {model:12} {str(pair):9} {len(splits):2} splits {h:.2f} h  "
                  + "  ".join(f"{n} {s}" for n, s in p.items() if n in ("v1", "v11", "v12", "gpipe")))
    # a model's moved pairs go last in a lane, after its home model's
    jobs = [[j for j, _ in lane] for lane in lanes]
    with open(c["out"], "w") as f:
        f.write('"""S2 run 1: the 24 fresh pairs, written by s2_fresh24_lists.py. PICKS: every version\'s frozen pick."""\n\n')
        f.write(f"LANES = {[lane[0][0] for lane in jobs]!r}\n\nLANE_JOBS = {pprint.pformat(jobs, width=110)}\n\n")
        f.write(f"ALL = {pprint.pformat(all_splits, width=110, compact=True)}\n\nPICKS = {pprint.pformat(picks, width=110)}\n")
    print("hours per lane:", [round(h, 2) for h in hours], "| configs:",
          [sum(len(all_splits[m][q]) for m, q in lane) for lane in jobs], "->", c["out"])


if __name__ == "__main__":
    main()
