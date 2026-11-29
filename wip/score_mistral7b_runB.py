"""Score the frozen graph ILP on Mistral-7B, P3 Run B steps 1-3 (+ the (8,2) 3rd run), exactly as
pre-registered in SCORING.md ("Pre-registered: Mistral-7B"). Measured = median over a split's runs.
Kendall tau needs the ILP prediction of every measured split (~1,350): ~15 min on the Mac.

    PYTHONPATH=<scratch>/pylib (PuLP < 3) .venv/bin/python wip/score_mistral7b_runB.py
"""
import os, statistics as st, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "mig_pp", "milp"), REPO, os.path.join(REPO, "tests")]
import runb_lists as rl
import graph_placement as g
from test_frozen_picks import config

L = "~/Desktop/AP/logs/"
EXPORTS = [("mig5_p3_runB_step1", "mistral7b_clock_"), ("mig5_p3_runB_step2", "mistral7b_s2_"),
           ("mig5_p3_runB_step3", "mistral7b_s3_"), ("mig5_p3_runB_step3b", "mistral7b_s3b_")]
for e, prefix in EXPORTS:  # every export is its own phase (finish checks were ALL OK)
    assert not rl.prefix_problems(L + e, prefix), (e, rl.prefix_problems(L + e, prefix))
data = rl.merge(*[rl.load(L + e) for e, _ in EXPORTS])
cfg = dict(config("mig5", "live"), model="mistral_7b")
GRAPH = rl.GRAPH_PICK
BASE = {"even": (8, 8, 8, 8), "GPC 3:2:1:1": (14, 9, 5, 4), "memory 4:2:1:1": (16, 8, 4, 4)}


def tau(xs, ys):
    c = d = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            p = (xs[i] - xs[j]) * (ys[i] - ys[j])
            c += p > 0
            d += p < 0
    return (c - d) / max(c + d, 1)


rows, base_rows = [], []
print(f"{'pair':8} {'n':>4} {'best (runs)':22} {'best s':>7} {'pick':16} {'runs':>4} {'pick s':>7} {'regret':>7} "
      f"{'rank':>9} {'2% grp':>6} {'tau':>5} {'pred/meas':>9}  verdict")
for pair in rl.PAIRS:
    runs = data[pair]
    med = {s: st.median(v) for s, v in runs.items()}
    best = min(med, key=med.get)
    b = med[best]
    group = [s for s, v in med.items() if v <= 1.02 * b]
    pick = GRAPH[pair]
    reg = 100 * (med[pick] / b - 1)
    order = sorted(med, key=med.get)
    rank = order.index(pick) + 1
    pred = {s: g.predict_ms(cfg, list(s), *pair) for s in med}
    t = tau([pred[s] for s in med], [med[s] for s in med])
    lvl = 100 * (pred[pick] / med[pick] - 1)
    ok = reg <= 2.0
    rows.append((pair, reg, ok, t))
    print(f"{str(pair):8} {len(med):4} {str(list(best)) + f' ({len(runs[best])})':22} {b / 1000:7.2f} {str(list(pick)):16} "
          f"{len(runs[pick]):4} {med[pick] / 1000:7.2f} {reg:+6.2f}% {f'{rank}/{len(med)}':>9} {len(group):6} {t:+5.2f} {lvl:+8.1f}%  "
          f"{'PASS' if ok else 'miss'}")
    br = {}
    for name, s in list(BASE.items()) + [("GPipe ILP", rl.GPIPE_PICK[pair])]:
        br[name] = (100 * (med[s] / b - 1), len(runs[s])) if s in med else None
    base_rows.append((pair, br))

regs = [r[1] for r in rows]
n_in = sum(r[2] for r in rows)
print(f"\nin the 2% group {n_in}/9 (need >= 7) | median regret {st.median(regs):.2f}% (need <= 1%) | "
      f"worst {max(regs):.2f}% (need <= 3%) | median tau {st.median(r[3] for r in rows):+.2f}")
verdict = n_in >= 7 and st.median(regs) <= 1.0 and max(regs) <= 3.0
print("ACCEPTANCE:", "PASS" if verdict else "FAIL")

print(f"\nbaselines, regret vs the best measured split (runs):")
names = list(BASE) + ["GPipe ILP"]
print(f"{'pair':8} " + " ".join(f"{n:>16}" for n in names))
for pair, br in base_rows:
    print(f"{str(pair):8} " + " ".join(f"{(f'{v[0]:+.2f}% ({v[1]})' if v else 'does not fit'):>16}" for v in (br[n] for n in names)))
for n in names:
    vals = [br[n][0] for _, br in base_rows if br[n]]
    print(f"  {n:16} median {st.median(vals):+.2f}%, worst {max(vals):+.2f}%, in 2% group {sum(v <= 2 for v in vals)}/{len(vals)}")
