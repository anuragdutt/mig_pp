"""Mistral-7B Run B: measured per-rank decode compute per microbatch (layer stack, CUDA events) vs the
frozen ILP's per-rank terms. Per pair: least-squares fit compute_r = a_r + b_r x layers_r over every
measured row; then the pick vs the best split, rank by rank."""
import os, statistics as st, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "mig_pp", "milp"), REPO, os.path.join(REPO, "tests")]
import json, runb_lists as rl, graph_placement as g
from test_frozen_picks import config

L = "~/Desktop/AP/logs/"
EXPORTS = ["mig5_p3_runB_step1", "mig5_p3_runB_step2", "mig5_p3_runB_step3", "mig5_p3_runB_step3b"]
rows = {}
for e in EXPORTS:
    for _, d in rl.last_run_block(L + e):
        for r in rl.read_rows(L + e, d):
            if r["status"] == "ok":
                rows.setdefault((int(r["batch_size"]), int(r["microbatch_size"])), []).append(r)
cfg = dict(config("mig5", "live"), model="mistral_7b")


def fit(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    ss = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys)); tot = sum((y - my) ** 2 for y in ys)
    return a, b, 1 - ss / tot


def ilp_decode(pair):
    """weighted mean over the decode step groups of each term's (per-layer, fixed) ms"""
    steps = g.prepare(cfg, *pair, cfg["samples"])[1:-1]
    W = sum(w for w, _, _ in steps)
    return {k: (sum(w * t[k][0] for w, t, _ in steps) / W, sum(w * t[k][1] for w, t, _ in steps) / W)
            for k in steps[0][1]}


for pair in [(8, 4), (16, 8), (32, 16), (8, 2), (16, 4), (32, 8)]:
    rs = rows[pair]
    t = ilp_decode(pair)
    print(f"\n=== {pair}: {len(rs)} rows; per-layer decode compute per microbatch, ms (measured fit | ILP Cg GPU | ILP Lc launch)")
    for r in range(4):
        xs = [json.loads(x["split"])[r] for x in rs]
        ys = [float(x[f"decode_compute_mean_ms_rank{r}"]) for x in rs]
        a, b, r2 = fit(xs, ys)
        print(f"  rank {r}: measured {b:.3f} (+{a:.2f} fixed, R2 {r2:.3f}) | Cg {t[f'Cg{r}'][0]:.3f} (+{t[f'Cg{r}'][1]:.2f}) "
              f"| Lc {t[f'Lc{r}'][0]:.3f} (+{t[f'Lc{r}'][1]:.2f})   measured/Cg {b / t[f'Cg{r}'][0]:.2f}")
    med = {}
    for x in rs:
        med.setdefault(tuple(json.loads(x["split"])), []).append(x)
    best = min(med, key=lambda s: st.median(float(x["total_latency_ms"]) for x in med[s]))
    pick = rl.GRAPH_PICK[pair]
    for name, s in (("best", best), ("pick", pick)):
        comp = [st.median(float(x[f"decode_compute_mean_ms_rank{r}"]) for x in med[s]) for r in range(4)]
        ilp = [t[f"Cg{r}"][0] * s[r] + t[f"Cg{r}"][1] for r in range(4)]
        lat = st.median(float(x["total_latency_ms"]) for x in med[s]) / 1000
        print(f"  {name} {list(s)}: measured {lat:.2f} s, predicted {g.predict_ms(cfg, list(s), *pair) / 1000:.2f} s; "
              f"per-rank compute ms measured {[round(c, 1) for c in comp]} | ILP GPU {[round(c, 1) for c in ilp]}")
