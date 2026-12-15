"""Score S2 fresh pairs (run 1 + run 2 pooled) against the sealed v1.1 / v1.2 criteria (SCORING.md,
"Result (scored Tue 2026-12-15, S2 run 1 + run 2)"); also S1 with run 2's s1gap / s1rep rows.
Neighbours are counted once: a rank 2 <-> 3 swap that gives the split back or repeats a one-layer
move is not a separate neighbour.

    PYTHONPATH=<pulplib> .venv/bin/python wip/score_s2.py
"""
import glob
import os
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "mig_pp", "milp"), REPO]
import s1_lists  # noqa: E402
import s1_stageC_lists as stc  # noqa: E402
import s2_fresh24_split_order as run1  # noqa: E402
import s2_run2_split_order as run2mod  # noqa: E402
import s2_lists  # noqa: E402
import s2_run2_lists as r2  # noqa: E402

LOGS = os.path.expanduser("~/Desktop/AP/logs")
R1 = glob.glob(f"{LOGS}/s2_fresh24/runs/*")[0]
R2 = glob.glob(f"{LOGS}/s2_run2/runs/*")[0]
NAMES = ("v1", "control1", "control2", "v11", "v12", "gpipe")
MODELS = ("vicuna_13b", "llama_13b", "qwen_14b", "mistral_24b")
PAIRS = [(24, 8), (48, 16), (24, 4), (48, 8), (24, 2), (48, 4)]


def uniq_nb(s, model, pair):
    """The split's distinct fitting neighbours: one-layer moves + rank 2 <-> 3 swap, itself excluded."""
    fits = r2.fits_for(model)
    return sorted({tuple(x) for x in s2_lists.neighbours(s) if fits(x, pair) and tuple(x) != tuple(s)})


def pool(*runs):
    out = {}
    for run in runs:
        for k, e in s1_lists.read_run(run).items():
            d = out.setdefault(k, {})
            for s, v in e["splits"].items():
                d.setdefault(s, []).extend(v)
    return out


def main():
    m1, m2 = s1_lists.read_run(R1), s1_lists.read_run(R2)
    data = pool(R1, R2)
    print(f"run1 {R1}\nrun2 {R2}\n")

    # ---- per-pair regrets
    reg = {n: {} for n in NAMES}
    info = {}
    for model in MODELS:
        for pair in PAIRS:
            d = data.get((model, pair), {})
            if not d:
                print("NO DATA", model, pair)
                continue
            med = {s: statistics.median(v) for s, v in d.items()}
            best = min(med, key=med.get)
            info[(model, pair)] = (best, med, d)
            for n in NAMES:
                p = tuple(run1.PICKS[model][pair][n])
                reg[n][(model, pair)] = (med[p] / med[best] - 1) * 100 if p in med else None

    print("Regret % per pair (pooled median; best = fastest measured; * = outside 2% group; - = pick not measured)")
    print(f"{'model':12} {'pair':8} {'best':18} " + " ".join(f"{n:>8}" for n in NAMES) + "  runs(pick v12)")
    for (model, pair), (best, med, d) in info.items():
        cells = []
        for n in NAMES:
            r = reg[n][(model, pair)]
            cells.append("       -" if r is None else f"{r:7.2f}{'*' if r > 2 else ' '}")
        nv = len(d.get(tuple(run1.PICKS[model][pair]["v12"]), []))
        print(f"{model:12} {str(pair):8} {str(list(best)):18} " + " ".join(cells) + f"  {nv}")

    def crit(n, keys):
        rs = [reg[n][k] for k in keys if reg[n].get(k) is not None]
        miss = sum(reg[n].get(k) is None for k in keys)
        inn = sum(r <= 2 for r in rs)
        return inn, len(rs), miss, (statistics.median(rs) if rs else None), (max(rs) if rs else None)

    print("\nCriteria. Overall: >=19/24 in 2% group, median <=1%, worst <=3%. Qwen: >=4/6, worst <=3%.")
    allk = list(info)
    qk = [k for k in allk if k[0] == "qwen_14b"]
    for n in NAMES:
        i, t, miss, med, worst = crit(n, allk)
        qi, qt, qmiss, _, qworst = crit(n, qk)
        ok1 = i >= 19 and med <= 1 and worst <= 3 and t + miss == 24
        ok2 = qi >= 4 and qworst <= 3
        tag = " (carries threshold)" if n in ("v11", "v12") else " (context)"
        print(f"  {n:9} overall {i}/{t} (+{miss} unmeasured) median {med:.2f}% worst {worst:.2f}% -> "
              f"{'PASS' if ok1 else 'FAIL'} | Qwen {qi}/{qt} worst {qworst:.2f}% -> {'PASS' if ok2 else 'FAIL'}{tag}")
    for model in MODELS:
        ks = [k for k in allk if k[0] == model]
        print("   ", model, "  ".join(f"{n} {crit(n, ks)[0]}/{crit(n, ks)[1]} worst {crit(n, ks)[4]:.2f}%"
                                      for n in ("v1", "v11", "v12")))

    # ---- noise: splits with a run in both run 1 and run 2
    diffs = []
    for k in allk:
        a, b = m1.get(k, {}).get("splits", {}), m2.get(k, {}).get("splits", {})
        for s in set(a) & set(b):
            diffs.append(abs(statistics.median(b[s]) / statistics.median(a[s]) - 1) * 100)
    diffs.sort()
    print(f"\nRun1 vs run2 same split: n={len(diffs)}, median |diff| {statistics.median(diffs):.2f}%, "
          f"p90 {diffs[int(0.9 * len(diffs))]:.2f}%, max {diffs[-1]:.2f}%")

    # did run 2 change the best (vs run 1 alone)?
    changed = []
    for k in allk:
        a = m1.get(k, {}).get("splits", {})
        if not a:
            continue
        b1 = min(a, key=lambda s: statistics.median(a[s]))
        if b1 != info[k][0]:
            med = info[k][1]
            changed.append((k, list(b1), list(info[k][0]), (med[b1] / med[info[k][0]] - 1) * 100))
    print(f"Best split changed by run 2 at {len(changed)}/{len(allk)} pairs:")
    for c in changed:
        print("   ", c[0], "run1 best", c[1], "-> now", c[2], f"(old best now +{c[3]:.2f}%)")

    # ---- verified local optimum
    print("\nVerified local optimum (every fitting one-layer move + 2<->3 swap of the best measured and slower):")
    cnt = {}
    for k, (best, med, d) in info.items():
        fits = r2.fits_for(k[0])
        nb = uniq_nb(best, *k)
        unmeasured = [s for s in nb if s not in med]
        faster = [s for s in nb if s in med and med[s] < med[best]]
        ok = not unmeasured and not faster
        cnt.setdefault(k[0], [0, 0])
        cnt[k[0]][0] += ok
        cnt[k[0]][1] += 1
        if not ok:
            print(f"    {k}: {len(unmeasured)} unmeasured of {len(nb)} neighbours")
    print("   ", {m: f"{a}/{b}" for m, (a, b) in cnt.items()},
          "total", f"{sum(a for a, _ in cnt.values())}/{sum(b for _, b in cnt.values())}")
    # other local minima within the measured set
    worst_lm = []
    for k, (best, med, d) in info.items():
        fits = r2.fits_for(k[0])
        for s, v in med.items():
            if s == best:
                continue
            nb = uniq_nb(s, *k)
            mnb = [x for x in nb if x in med]
            if len(mnb) >= 3 and all(med[x] > v for x in mnb):
                worst_lm.append(((v / med[best] - 1) * 100, k, list(s), len(mnb), len(nb)))
    worst_lm.sort(reverse=True)
    print(f"    other local minima (>=3 measured neighbours, all slower): {len(worst_lm)}; worst 3:",
          [(f"+{a:.2f}%", k, s) for a, k, s, _, _ in worst_lm[:3]])

    # ---- S1 (development only): v1.2's S1 picks with run 2's s1gap + s1rep
    s1data, where, _ = stc.read_s1(LOGS)
    s1 = {}
    for model, pairs in s1data.items():
        for pair, splits in pairs.items():
            s1[(model, pair)] = {tuple(stc.parse_split(s)): list(v) for s, v in splits.items()}
    n_add = 0
    for k, e in m2.items():
        if k in s1 or (k[0] in s1data and k[1] in s1data[k[0]]):
            for s, v in e["splits"].items():
                s1.setdefault(k, {}).setdefault(s, []).extend(x / 1000 for x in v)  # S1 in s, run2 in ms
                n_add += len(v)
    print(f"\nS1 + run 2 (s1gap / s1rep): {n_add} rows added. DEVELOPMENT numbers (v1.2 was developed on S1).")
    import s1_picks
    vers = {"v1": s1_picks.GRAPH, "v12": run2mod.S1_V12}
    for n, table in vers.items():
        tot = [0, 0, 0]
        per = {}
        for model in MODELS:
            p_, f_, u_ = 0, 0, 0
            for pair, pick in table.get(model, {}).items():
                med = {s: statistics.median(v) for s, v in s1[(model, pair)].items()}
                best = min(med.values())
                pk = tuple(pick)
                if pk not in med:
                    u_ += 1
                elif med[pk] / best - 1 <= 0.02:
                    p_ += 1
                else:
                    f_ += 1
            per[model] = f"{p_}/{f_}/{u_}"
            tot = [tot[0] + p_, tot[1] + f_, tot[2] + u_]
        print(f"    {n:4} pass/fail/unmeasured", per, "all", "/".join(map(str, tot)))
    # S1 local optima after run 2
    vlo = {}
    for (model, pair), d in s1.items():
        med = {s: statistics.median(v) for s, v in d.items()}
        best = min(med, key=med.get)
        fits = r2.fits_for(model)
        nb = uniq_nb(best, model, pair)
        ok = all(s in med and med[s] > med[best] for s in nb)
        vlo.setdefault(model, [0, 0])
        vlo[model][0] += ok
        vlo[model][1] += 1
    print("    S1 verified local optima now:", {m: f"{a}/{b}" for m, (a, b) in vlo.items()},
          "total", f"{sum(a for a, _ in vlo.values())}/{sum(b for _, b in vlo.values())}")


main()
