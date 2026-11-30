"""Score the frozen graph ILP on Qwen2.5-7B, P3 on mig5, as pre-registered in SCORING.md
("Pre-registered: Qwen2.5-7B, held-out main-condition test"). Run only after qwen7b_freeze.py has
written qwen7b_picks.py: without it nothing is read.

Measured = median over a split's runs. Per pair: best measured split, the pick's regret, rank, the 2%
group, Kendall tau over the measured list (ILP prediction of every measured split, every decode step),
the predicted level (not scored), the GPipe ILP pick and the baselines (memory [14, 7, 4, 3] measured;
even and GPC predicted infeasible), v2's picks if frozen. Acceptance: >= 7 of 9 in the 2% group, median
regret <= 1%, worst <= 3%. Steps 1-3 (+ 3b) are scored. The verdict is FINAL only when step 3's export
has an ok row for every split of qwen7b_step3_split_order, the noise check has run (noise "clean" or
"flagged"), and, if flagged, step 3b's export covers every split of qwen7b_step3b_split_order; else
PROVISIONAL, with the reasons printed.

    PYTHONPATH=<scratch>/pylib .venv/bin/python wip/score_qwen7b.py
"""
import importlib
import os
import statistics as st
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "mig_pp", "milp"), REPO]
import graph_placement as g  # noqa: E402
import qwen7b_freeze  # noqa: E402
import runb_lists as rl  # noqa: E402


def tau(xs, ys):
    c = d = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            p = (xs[i] - xs[j]) * (ys[i] - ys[j])
            c += p > 0
            d += p < 0
    return (c - d) / max(c + d, 1)


def covered(export, module_name):
    """Splits of a step module with no ok row in that step's export: [(pair, split)]."""
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return [("module", module_name + " missing")]
    got = rl.load(export)
    return [(pair, list(s)) for pair, splits in mod.ALL.items() for s in splits
            if tuple(s) not in got.get(pair, {})]


def final_problems(c):
    """Why the score is not final yet ([] = final)."""
    ex, why = c["exports"], []
    why += [f"no step {k} export" for k in (1, 2, 3) if k not in ex]
    if 3 in ex:
        miss = covered(ex[3][0], c["step3_module"])
        if miss:
            why.append(f"step 3 incomplete ({len(miss)} splits without an ok row)")
    if c["noise"] not in ("clean", "flagged"):
        why.append(f"noise check {c['noise']!r}")
    if c["noise"] == "flagged":
        if "3b" not in ex:
            why.append("noise check flagged, no step 3b export")
        else:
            miss = covered(ex["3b"][0], c["step3b_module"])
            if miss:
                why.append(f"step 3b incomplete ({len(miss)} splits without an ok row)")
    return why


def main(config=None):
    CONFIG = config or dict(
        model="qwen_7b",
        picks_module="qwen7b_picks",
        # step -> (export, step-name prefix); add 2, 3 and 3b as they come
        exports={1: ("~/Desktop/AP/logs/mig5_p3_qwen_step1", "qwen7b_s1_")},
        noise="pending",  # runb_noise_check.py outcome: "pending", "clean" or "flagged" (3b runs)
        step3_module="qwen7b_step3_split_order",
        step3b_module="qwen7b_step3b_split_order",
    )
    c = CONFIG
    try:
        picks = importlib.import_module(c["picks_module"])
    except ImportError:
        raise SystemExit(f"NOTHING READ: no {c['picks_module']}.py; run qwen7b_freeze.py first (the seal)")
    spec = rl.MODELS[c["model"]]
    for e, prefix in c["exports"].values():
        problems = rl.prefix_problems(e, prefix)
        if problems:
            raise SystemExit("NOTHING SCORED:\n  " + "\n  ".join(problems))
    data = rl.merge(*[rl.load(e) for e, _ in c["exports"].values()])
    cfg = dict(qwen7b_freeze.config_for("v1"), model=c["model"])
    base = dict(zip(["even", "GPC 3:2:1:1", "memory 4:2:1:1"], map(tuple, spec["baselines"])))
    others = list(base.items()) + [("GPipe ILP", None)] + ([("graph v2", None)] if hasattr(picks, "GRAPH_V2") else [])

    # reproduction: the frozen predictions (the freeze stores predict_ms of each pick)
    for pair in rl.PAIRS:
        pred = round(g.predict_ms(cfg, list(picks.GRAPH_V1[pair]), *pair), 1)
        assert abs(pred - picks.PRED_V1[pair]) < 0.2, (pair, pred, picks.PRED_V1[pair])

    why = final_problems(c)
    want = not why
    print(f"Qwen2.5-7B score, PRIMARY {picks.PRIMARY}, exports: {[e for e, _ in c['exports'].values()]}")
    print("FINAL inputs" if want else "** PROVISIONAL: " + "; ".join(why) + " **")
    print()
    print(f"{'pair':8} {'n':>4} {'best (runs)':22} {'best s':>7} {'pick (runs)':22} {'regret':>8} "
          f"{'rank':>8} {'2%grp':>5} {'tau':>5} {'pred/meas':>9}  verdict")
    rows = []
    for pair in rl.PAIRS:
        runs = data[pair]
        med = {s: st.median(v) for s, v in runs.items()}
        best = min(med, key=med.get)
        b = med[best]
        pick = tuple(picks.GRAPH[pair])
        if pick not in med:
            print(f"{str(pair):8} pick {list(pick)} not measured yet")
            continue
        reg = 100 * (med[pick] / b - 1)
        rank = sorted(med, key=med.get).index(pick) + 1
        steps = g.prepare(cfg, *pair, None)
        pred = {s: g.evaluate(list(s), steps, cfg) for s in med}
        t = tau([pred[s] for s in med], [med[s] for s in med])
        lvl = 100 * (pred[pick] / med[pick] - 1)
        group = sum(v <= 1.02 * b for v in med.values())
        ok = reg <= 2.0
        br = {}
        for name, s in others:
            s = s or tuple(picks.GPIPE[pair] if name == "GPipe ILP" else picks.GRAPH_V2[pair])
            br[name] = (100 * (med[s] / b - 1), len(runs[s])) if s in med else None
        rows.append((pair, reg, ok, t, br))
        bs = f"{list(best)} ({len(runs[best])})"
        ps = f"{list(pick)} ({len(runs[pick])})"
        print(f"{str(pair):8} {len(med):4} {bs:22} {b / 1000:7.2f} {ps:22} {reg:+7.2f}% {f'{rank}/{len(med)}':>8} "
              f"{group:5} {t:+5.2f} {lvl:+8.1f}%  {'in group' if ok else 'MISS'}")

    regs = [r[1] for r in rows]
    n_in = sum(r[2] for r in rows)
    print(f"\nin the 2% group {n_in}/{len(rows)} (need >= 7 of 9) | median regret {st.median(regs):.2f}% (need <= 1%) | "
          f"worst {max(regs):.2f}% (need <= 3%) | median tau {st.median(r[3] for r in rows):+.2f}")
    verdict = len(rows) == 9 and n_in >= 7 and st.median(regs) <= 1.0 and max(regs) <= 3.0
    print("ACCEPTANCE:", ("PASS" if verdict else "FAIL") + ("" if want else " (PROVISIONAL)"))

    print("\nbaselines and context, regret vs the best measured split (runs):")
    names = [n for n, _ in others]
    print(f"{'pair':8} " + " ".join(f"{n:>17}" for n in names))
    for pair, _, _, _, br in rows:
        print(f"{str(pair):8} " + " ".join(f"{(f'{v[0]:+.2f}% ({v[1]})' if v else 'not measured'):>17}"
                                            for v in (br[n] for n in names)))
    for n in names:
        vals = [br[n][0] for *_, br in rows if br[n]]
        print(f"  {n:16} " + (f"median {st.median(vals):+.2f}%, worst {max(vals):+.2f}%, in 2% group "
                               f"{sum(v <= 2 for v in vals)}/{len(vals)}" if vals else
                               "never measured (predicted infeasible)" if n in ("even", "GPC 3:2:1:1") else "not measured"))


if __name__ == "__main__":
    main()
