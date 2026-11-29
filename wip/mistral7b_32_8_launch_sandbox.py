"""Sandbox experiment (nothing in the repo changes): is the (32,8) miss the ILP's CPU launch time?
Variant: every Lc term (per layer and fixed) x f. For each f, at (32,8), against Run B's measurements:
  - T23 flush block per send (ranks 0-2) and T25 handshake wait per recv (ranks 1-3), from the step
    graph's event times, best [20,9,2,1] and pick [20,8,3,1];
  - the 9 one-layer moves from the best: predicted vs measured ms per decode step;
  - the pick within the measured list at all 9 pairs, and its measured regret.
The ILP evaluates 8 sampled decode steps (samples=8, as the frozen optimisation)."""
import glob, json, os, re, statistics as st, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(REPO, "mig_pp", "milp"), REPO, os.path.join(REPO, "tests")]
import graph_placement as g, runb_lists as rl  # the frozen ILP, read only: the variant scales Lc here
from test_frozen_picks import config
L = "~/Desktop/AP/logs/"
EXPORTS = ["mig5_p3_runB_step1", "mig5_p3_runB_step2", "mig5_p3_runB_step3", "mig5_p3_runB_step3b"]
data = rl.merge(*[rl.load(L + e) for e in EXPORTS])
med = {p: {s: st.median(v) for s, v in d.items()} for p, d in data.items()}
cfg = dict(config("mig5", "live"), model="mistral_7b")
PAIR, BEST, PICK = (32, 8), (20, 9, 2, 1), (20, 8, 3, 1)

# measured T23 / T25 per split at (32,8): median over runs of the per-run mean
rx = re.compile(r"\[(T2[235])\]\[rank(\d)\] (.*)")
meas_t = {}
for e in EXPORTS[:3]:
    for line in open(os.path.expanduser(L + e) + "/investigation_runs.txt"):
        if "b32_mb8" not in line or line.startswith("#"):
            continue
        for f in glob.glob(os.path.expanduser(f"{L}{e}/{line.split()[1]}/gpu0/*/logs/transport_*.log")):
            cur = {}
            for ln in open(f):
                m = rx.search(ln)
                if not m:
                    continue
                tag, r, rest = m.group(1), int(m.group(2)), m.group(3)
                if tag == "T22":
                    cur[r] = tuple(int(x) for x in re.search(r"split=\[([^\]]+)\]", rest).group(1).split(","))
                elif r in cur and (v := re.search(r"mean=([\d.]+)ms", rest)):
                    meas_t.setdefault(cur[r], {}).setdefault((tag, r), []).append(float(v.group(1)))


def scaled(steps, f):
    out = []
    for w, terms, graph in steps:
        t = dict(terms)
        for k in t:
            if k.startswith("Lc"):
                t[k] = (t[k][0] * f, t[k][1] * f)
        out.append((w, t, graph))
    return out


def waits(split, steps):
    """weighted mean over decode groups: T23 per rank 0-2, T25 per rank 1-3 (ms)."""
    acc, W = {}, 0.0
    for w, terms, (edges, order) in steps[1:-1]:
        tm = g.term_ms_for(list(split), terms)
        et = g.event_times(edges, order, tm)
        N = sum(1 for n in order if n != "END" and n[0] == "A" and n[1] == 0)
        for r in range(4):
            lc = tm[f"Lc{r}"]
            for k in range(N):
                if r < 3:  # CPU reaches FLUSH(k) after LAUNCH(k+1) (or after the loop); waits for D2H(k)
                    c = et[("A", r, k + 1)] + lc if k < N - 1 else et[("A", r, k)] + lc
                    acc[("T23", r)] = acc.get(("T23", r), 0) + w * max(0.0, et[("X", r, k)] - c) / N
                if r > 0:  # CPU ready to wait for k: after FLUSH(k-2) / LAUNCH(k-1) (last rank: LAUNCH(k-1))
                    if k == 0:
                        ready = 0.0
                    elif k == 1 or r == 3:
                        ready = et[("A", r, k - 1)] + lc
                    else:
                        ready = et[("P", r, k - 2)]
                    acc[("T25", r)] = acc.get(("T25", r), 0) + w * max(0.0, et[("P", r - 1, k)] - ready) / N
        W += w
    return {k: v / W for k, v in acc.items()}


base = {p: g.prepare(cfg, *p, cfg["samples"]) for p in rl.PAIRS}
mv = []
for i in range(4):
    for j in range(4):
        s = list(BEST); s[i] -= 1; s[j] += 1
        if i != j and min(s) >= 1 and tuple(s) in med[PAIR]:
            mv.append((f"{i}->{j}", tuple(s), (med[PAIR][tuple(s)] - med[PAIR][BEST]) / 512))
fmt = lambda d, tag, rs: " ".join(f"{d[(tag, r)]:5.2f}" for r in rs)
mt = lambda s, tag, rs: " ".join(f"{st.median(meas_t[s][(tag, r)]):5.2f}" for r in rs)
print(f"measured at (32,8): best T23 {mt(BEST, 'T23', range(3))} T25 {mt(BEST, 'T25', range(1, 4))} | "
      f"pick T23 {mt(PICK, 'T23', range(3))} T25 {mt(PICK, 'T25', range(1, 4))}")
print("moves measured (ms/step): " + " ".join(f"{n} {d:+.2f}" for n, _, d in mv))
for f in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
    st8 = scaled(base[PAIR], f)
    wb, wp = waits(BEST, st8), waits(PICK, st8)
    tb = g.evaluate(list(BEST), st8, cfg)
    pm = [(g.evaluate(list(s), st8, cfg) - tb) / 512 for _, s, _ in mv]
    mae = st.mean(abs(p - d) for p, (_, _, d) in zip(pm, mv))
    sign = sum((p > 0) == (d > 0) for p, (_, _, d) in zip(pm, mv))
    regs = []
    for p in rl.PAIRS:
        sp = scaled(base[p], f)
        pick = min(med[p], key=lambda s: g.evaluate(list(s), sp, cfg))
        regs.append(100 * (med[p][pick] / min(med[p].values()) - 1))
    print(f"\nf={f:.2f}: best T23 {fmt(wb, 'T23', range(3))} T25 {fmt(wb, 'T25', range(1, 4))} | "
          f"pick T23 {fmt(wp, 'T23', range(3))} T25 {fmt(wp, 'T25', range(1, 4))}")
    print(f"   moves predicted: " + " ".join(f"{n} {p:+.2f}" for (n, _, _), p in zip(mv, pm))
          + f"   | MAE {mae:.2f} ms/step, sign right {sign}/{len(mv)}")
    print(f"   pick in measured list, regret per pair: " + " ".join(f"{x:.2f}" for x in regs)
          + f"  -> in 2% group {sum(x <= 2 for x in regs)}/9, median {st.median(regs):.2f}%, worst {max(regs):.2f}%")
