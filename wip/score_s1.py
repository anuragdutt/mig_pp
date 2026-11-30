"""Score the frozen S1 graph ILP (v1, s1_picks.py) on mig-s-1: stages A + B + the repeat, main condition.

Per (model, pair), on the GPU its jobs ran on: measured = median over a split's runs; the best
measured split; the pick's regret, rank and whether it is in the 2% group; Kendall tau between the
ILP's prediction (every decode step, that GPU's probe set, the frozen v1 config) and the measured
medians; the GPipe ILP pick and the baselines (even, GPC 3:2:1:1, memory 4:2:1:1) scored the same
way. "nbrs" = one-layer moves of the best (>= 1 layer per rank, fits in memory) never measured.

No S1 acceptance threshold is pre-registered. Mistral-7B's (>= 7/9 in the 2% group, median regret
<= 1%, worst <= 3%) is printed for comparison only. Provisional: S2's stages C/D repeat the
near-best splits.

    PYTHONPATH=<scratch>/pylib .venv/bin/python wip/score_s1.py
"""
import glob
import json
import os
import statistics as st
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "mig_pp", "milp"), REPO]
import graph_placement as g  # noqa: E402
import memory_limits  # noqa: E402
import probe_constants  # noqa: E402
import s1_freeze  # noqa: E402
import s1_lists  # noqa: E402
import s1_picks  # noqa: E402
import s1_stageA_split_order as stage_a  # noqa: E402


def tau(xs, ys):
    c = d = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            p = (xs[i] - xs[j]) * (ys[i] - ys[j])
            c += p > 0
            d += p < 0
    return (c - d) / max(c + d, 1)


def load(export):
    """{(model, pair): {split: [ms]}} and {(model, pair): {gpu}} from one export's run directory."""
    run = s1_lists.resolve_run(os.path.join(os.path.expanduser(export), "runs", "*"))
    data = {k: v["splits"] for k, v in s1_lists.read_run(run).items()}
    gpus = {}
    for jpath in glob.glob(os.path.join(run, "gpu*", "*", "job.json")):
        with open(jpath) as f:
            job = json.load(f)
        key = (job["model_key"], tuple(job["batch_mb_pairs"][0]))
        gpus.setdefault(key, set()).add(int(jpath.split(os.sep)[-3][3:]))
    return data, gpus


def neighbours_unmeasured(model, pair, split, measured):
    mm = memory_limits.MemoryModel(memory_limits.REFERENCE_SHAPES[model])
    out = []
    for c in s1_lists.one_layer_moves(split) + [(split[0], split[1], split[3], split[2])]:
        if c != split and c not in measured and min(c) >= 1 and not mm.oom_ranks(list(c), *pair, s1_lists.SLICE_GB):
            out.append(c)
    return sorted(set(out))


def main():
    CONFIG = dict(
        exports=["~/Desktop/AP/logs/s1_stageA", "~/Desktop/AP/logs/s1_stageB", "~/Desktop/AP/logs/s1_repeat"],
        sets_dir=os.path.join(REPO, "mig_pp", "milp", "probe_sets"),
        group_pct=2.0,
        tau=True,  # predicts every measured split (prepare once per pair)
    )
    c = CONFIG

    # which GPU each (model, pair) ran on: stage A's lanes; every export must agree
    home = {(m, tuple(p)): gpu for gpu, lane in enumerate(stage_a.LANE_JOBS) for m, p in lane}
    data = {}
    for e in c["exports"]:
        part, gpus = load(e)
        for key, used in gpus.items():
            assert used == {home[key]}, (e, key, used, home[key])
        for key, splits in part.items():
            for s, v in splits.items():
                data.setdefault(key, {}).setdefault(s, []).extend(v)
    sets = [probe_constants.load(os.path.join(c["sets_dir"], f"mig-s-1-gpu{i}.json")) for i in range(4)]

    pairs = [p for ps in s1_lists.GROUPS.values() for p in ps]
    rows = {}
    t0 = time.time()
    for model in s1_lists.LANES:
        L = memory_limits.REFERENCE_SHAPES[model]["L"]
        base = dict(zip(["even", "GPC 3:2:1:1", "memory 4:2:1:1"], map(tuple, s1_lists.baselines(L))))
        for pair in pairs:
            runs = data[(model, pair)]
            med = {s: st.median(v) for s, v in runs.items()}
            best = min(med, key=med.get)
            b = med[best]
            pick = tuple(s1_picks.GRAPH[model][pair])
            cfg = s1_freeze.config_for(sets[home[(model, pair)]], model, "v1")
            # reproduction: the frozen prediction of the pick (samples 8, as the freeze)
            pred8 = round(g.evaluate(list(pick), g.prepare(cfg, *pair, cfg["samples"]), cfg), 1)
            assert abs(pred8 - s1_picks.PRED_V1[model][pair]) < 0.2, (model, pair, pred8, s1_picks.PRED_V1[model][pair])
            r = dict(n=len(med), best=best, b=b, best_runs=len(runs[best]), pick=pick,
                     pick_runs=len(runs.get(pick, [])), group=sum(v <= b * (1 + c["group_pct"] / 100) for v in med.values()),
                     nbrs=neighbours_unmeasured(model, pair, best, med))
            if pick in med:
                order = sorted(med, key=med.get)
                r.update(reg=100 * (med[pick] / b - 1), rank=order.index(pick) + 1)
            if c["tau"]:
                steps = g.prepare(cfg, *pair, None)
                pred = {s: g.evaluate(list(s), steps, cfg) for s in med}
                r["tau"] = tau([pred[s] for s in med], [med[s] for s in med])
                r["lvl"] = 100 * (pred[pick] / med[pick] - 1) if pick in med else None
            r["base"] = {}
            for name, s in list(base.items()) + [("GPipe ILP", tuple(s1_picks.GPIPE[model][pair]))]:
                r["base"][name] = (100 * (med[s] / b - 1), len(runs[s])) if s in med else None
            # repeat noise: splits with >= 2 runs, spread / min
            r["rep"] = [100 * (max(v) / min(v) - 1) for v in runs.values() if len(v) >= 2]
            rows[(model, pair)] = r
        print(f"[{model} done, {time.time() - t0:.0f} s]", file=sys.stderr)

    print("S1 score: frozen graph ILP v1 (s1_picks.py) vs stages A + B + repeat, measured = median over runs\n")
    allregs = []
    for model in s1_lists.LANES:
        print(f"== {model}")
        print(f"{'pair':8} {'gpu':>3} {'n':>4} {'best (runs)':22} {'best s':>8} {'pick (runs)':22} {'regret':>10} {'rank':>8} "
              f"{'2%grp':>5} {'tau':>5} {'pred/meas':>9} {'nbrs':>4}")
        regs = []
        for pair in pairs:
            r = rows[(model, pair)]
            reg = r.get("reg")
            regs.append(reg)
            best = f"{list(r['best'])} ({r['best_runs']})"
            pick = f"{list(r['pick'])} ({r['pick_runs']})"
            regret = f"{reg:+.2f}%" if reg is not None else "unmeasured"
            rank = f"{r['rank']}/{r['n']}" if reg is not None else "-"
            t = f"{r['tau']:+.2f}" if "tau" in r else "-"
            lvl = f"{r['lvl']:+.1f}%" if r.get("lvl") is not None else "-"
            print(f"{str(pair):8} {home[(model, pair)]:3} {r['n']:4} {best:22} {r['b'] / 1000:8.2f} {pick:22} {regret:>10} "
                  f"{rank:>8} {r['group']:5} {t:>5} {lvl:>9} {len(r['nbrs']):4}")
        got = [x for x in regs if x is not None]
        n_in = sum(x <= c["group_pct"] for x in got)
        allregs += got
        taus = [rows[(model, p)]["tau"] for p in pairs if "tau" in rows[(model, p)]]
        print(f"  in the 2% group {n_in}/{len(got)} | median regret {st.median(got):.2f}% | worst {max(got):.2f}%"
              + (f" | median tau {st.median(taus):+.2f}" if taus else "") + (f" | {len(pairs) - len(got)} picks unmeasured" if len(got) < len(pairs) else ""))
        rep = [x for p in pairs for x in rows[(model, p)]["rep"]]
        if rep:
            print(f"  repeat spread (splits with >= 2 runs, n={len(rep)}): median {st.median(rep):.2f}%, worst {max(rep):.2f}%")
        print()

    n_in = sum(x <= c["group_pct"] for x in allregs)
    print(f"ALL 4 MODELS: in the 2% group {n_in}/{len(allregs)} | median regret {st.median(allregs):.2f}% | worst {max(allregs):.2f}%")
    print("(Mistral-7B's acceptance, comparison only: >= 7/9 in the group, median <= 1%, worst <= 3%)\n")

    names = ["even", "GPC 3:2:1:1", "memory 4:2:1:1", "GPipe ILP"]
    print("baselines, regret vs the best measured split:")
    for model in s1_lists.LANES:
        parts = []
        for n in names:
            vals = [rows[(model, p)]["base"][n][0] for p in pairs if rows[(model, p)]["base"][n]]
            parts.append(f"{n} " + (f"med {st.median(vals):+.1f}% worst {max(vals):+.1f}% in-grp {sum(v <= 2 for v in vals)}/{len(vals)}"
                                    if vals else "not measured"))
        graph = [rows[(model, p)]["reg"] for p in pairs if "reg" in rows[(model, p)]]
        print(f"  {model:12} graph med {st.median(graph):+.2f}% | " + " | ".join(parts))
    for n in names:
        vals = [rows[(m, p)]["base"][n][0] for m in s1_lists.LANES for p in pairs if rows[(m, p)]["base"][n]]
        print(f"  all          {n:16} median {st.median(vals):+.1f}%, worst {max(vals):+.1f}%, in 2% group "
              f"{sum(v <= 2 for v in vals)}/{len(vals)} (measured at {len(vals)}/{len(rows)} pairs)")
    wins = sum(all(rows[k]["reg"] <= rows[k]["base"][n][0] for n in names if rows[k]["base"][n]) for k in rows if "reg" in rows[k])
    print(f"  graph ILP regret <= every measured baseline's at {wins}/{len(rows)} pairs")
    for k in rows:
        beat = [f"{n} {rows[k]['base'][n][0]:+.2f}%" for n in names
                if rows[k]["base"][n] and rows[k]["base"][n][0] < rows[k]["reg"]]
        if beat:
            print(f"    {k[0]:12} {str(k[1]):9} graph {rows[k]['reg']:+.2f}% beaten by: {', '.join(beat)}")


if __name__ == "__main__":
    main()
