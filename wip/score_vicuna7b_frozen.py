"""Re-score Vicuna-7B (the development model) with the frozen setup Mistral-7B was scored with:
graph ILP, probe set mig5 (v7.1), live gap, clock="fast", exact search, seq 64, 512 tokens,
samples 8, min_last_rank_layers 1. Data: only what counts under the main condition (runs.md):
run 17's max blocks (mig3 = mig5's card; blocks 2+3 at the problem pairs, block 5 at (32,8)
(16,2) (32,4)), P3 Run A's 1-thread passes ((32,16), (16,8)), P2's (32,2) at max (mig4), and the
top-up (baselines, mig5, 2 passes). Measured = median over a split's runs, all sources pooled.
Result in SCORING.md ("Vicuna-7B re-scored with the frozen setup"). ~5 min (tau predicts every split).

    PYTHONPATH=<scratch>/pylib (PuLP < 3) .venv/bin/python wip/score_vicuna7b_frozen.py
"""
import csv, glob, json, os, re, statistics as st, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "mig_pp", "milp"), REPO, os.path.join(REPO, "tests")]
import graph_placement as g, gpipe_placement as gp
from test_frozen_picks import config

L = os.path.expanduser("~/Desktop/AP/logs/")
SOURCES = [  # (export, step-name regex, label)
    ("mig3_run17c", r"^clock_blk0[23]_max_b(8_mb4|16_mb8|16_mb4|8_mb2)$", "run17 max blk2+3"),
    ("mig3_run17c", r"^clock_blk05_max_b(32_mb8|16_mb2|32_mb4)$", "run17 blk5"),
    ("mig4_p2_5_clock", r"^clock_blk01_max_b32_mb2$", "P2 mig4"),
    ("mig5_p3_runA", r"^clock_blk0[13]_max-t1_", "RunA 1-thread"),
    ("mig5_p3_vicuna_topup", r"^vicuna7b_vtop_clock_blk0[12]_max-t1_", "top-up"),
]
data, srcs = {}, {}
for exp, rx, label in SOURCES:
    for line in open(L + exp + "/investigation_runs.txt"):
        if line.startswith("#") or not line.strip():
            continue
        step, d = line.split()[:2]
        if not re.search(rx, step):
            continue
        files = glob.glob(f"{L}{exp}/{d}/gpu*/*/mig_benchmark_results.csv")
        assert len(files) == 1, (exp, step, files)
        for r in csv.DictReader(open(files[0])):
            if r["status"] != "ok":
                continue
            pair = (int(r["batch_size"]), int(r["microbatch_size"]))
            data.setdefault(pair, {}).setdefault(tuple(json.loads(r["split"])), []).append(float(r["total_latency_ms"]))
            srcs.setdefault(pair, set()).add(label)

cfg = config("mig5", "live")  # model vicuna_7b: the frozen setup with Mistral's probe set
PAIRS = [(8, 4), (16, 8), (32, 16), (8, 2), (16, 4), (32, 8), (16, 2), (32, 4), (32, 2)]
BASE = {"even": (8, 8, 8, 8), "GPC 3:2:1:1": (14, 9, 5, 4), "memory 4:2:1:1": (16, 8, 4, 4)}


def tau(xs, ys):
    c = d = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            p = (xs[i] - xs[j]) * (ys[i] - ys[j])
            c += p > 0
            d += p < 0
    return (c - d) / max(c + d, 1)


rows, brows = [], []
print(f"{'pair':8} {'n':>3} {'best':18} {'best s':>7} {'frozen pick':15} {'runs':>4} {'regret':>7} {'rank':>7} {'2%grp':>5} {'tau':>5}  sources")
for pair in PAIRS:
    med = {s: st.median(v) for s, v in data[pair].items()}
    best = min(med, key=med.get); b = med[best]
    pick, _ = g.optimize_placement(cfg, *pair); pick = tuple(pick)
    group = [s for s, v in med.items() if v <= 1.02 * b]
    if pick not in med:
        print(f"{str(pair):8} pick {list(pick)} NOT MEASURED"); rows.append((pair, None, False, None)); continue
    reg = 100 * (med[pick] / b - 1)
    rank = sorted(med, key=med.get).index(pick) + 1
    pred = {s: g.predict_ms(cfg, list(s), *pair) for s in med}
    t = tau([pred[s] for s in med], [med[s] for s in med])
    rows.append((pair, reg, reg <= 2.0, t))
    print(f"{str(pair):8} {len(med):3} {str(list(best)):18} {b / 1000:7.2f} {str(list(pick)):15} {len(data[pair][pick]):4} "
          f"{reg:+6.2f}% {f'{rank}/{len(med)}':>7} {len(group):5} {t:+5.2f}  {', '.join(sorted(srcs[pair]))}")
    gpick, _ = gp.optimize_placement(cfg, *pair)
    br = {n: (100 * (med[s] / b - 1), len(data[pair][s])) if s in med else None
          for n, s in list(BASE.items()) + [("GPipe ILP", tuple(gpick))]}
    brows.append((pair, br, tuple(gpick)))

regs = [r[1] for r in rows if r[1] is not None]
print(f"\nin the 2% group {sum(r[2] for r in rows)}/9 | median regret {st.median(regs):.2f}% | worst {max(regs):.2f}% | "
      f"median tau {st.median(r[3] for r in rows if r[3] is not None):+.2f}  (Mistral's acceptance: >= 7/9, <= 1%, <= 3%)")
names = list(BASE) + ["GPipe ILP"]
print(f"\nbaselines, regret vs the best (runs); 'not measured' = not in the data (even: does not fit at 6 pairs)")
print(f"{'pair':8} " + " ".join(f"{n:>16}" for n in names) + "   GPipe pick")
for pair, br, gpk in brows:
    print(f"{str(pair):8} " + " ".join(f"{(f'{v[0]:+.2f}% ({v[1]})' if v else 'not measured'):>16}" for v in (br[n] for n in names)) + f"   {list(gpk)}")
for n in names:
    vals = [br[n][0] for _, br, _ in brows if br[n]]
    if vals:
        print(f"  {n:16} median {st.median(vals):+.2f}%, worst {max(vals):+.2f}%, in 2% group {sum(v <= 2 for v in vals)}/{len(vals)}")
