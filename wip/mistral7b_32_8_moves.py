"""Mistral-7B Run B: cost of each one-layer move from the best split, measured (median over runs) vs
the frozen ILP's prediction, in ms per decode step (512 steps). Diagnostic only."""
import os, statistics as st, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "mig_pp", "milp"), REPO, os.path.join(REPO, "tests")]
import runb_lists as rl, graph_placement as g
from test_frozen_picks import config
L = "~/Desktop/AP/logs/"
data = rl.merge(*[rl.load(L + e) for e in ["mig5_p3_runB_step1", "mig5_p3_runB_step2", "mig5_p3_runB_step3", "mig5_p3_runB_step3b"]])
cfg = dict(config("mig5", "live"), model="mistral_7b")
for pair in [(32, 8), (16, 4), (8, 2), (32, 16), (16, 8), (8, 4)]:
    med = {s: st.median(v) for s, v in data[pair].items()}
    best = min(med, key=med.get)
    pb = g.predict_ms(cfg, list(best), *pair)
    print(f"\n{pair}: from the best {list(best)}; ms per decode step, measured | ILP   (runs)")
    for i in range(4):
        for j in range(4):
            if i == j or best[i] <= 1:
                continue
            s = list(best); s[i] -= 1; s[j] += 1; s = tuple(s)
            if s not in med:
                continue
            dm = (med[s] - med[best]) / 512
            dp = (g.predict_ms(cfg, list(s), *pair) - pb) / 512
            flag = "  <- ILP says faster, measured slower" if dp < 0 < dm else ""
            print(f"  rank {i} -> rank {j} {str(list(s)):15}: {dm:+6.2f} | {dp:+6.2f}   ({len(data[pair][s])}){flag}")
