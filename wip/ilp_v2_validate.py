"""
ILP v2 validation on earlier data, run at the S1 handoff once probe v7.2 has measured launch with a
deep GPU queue (before stage A's data is opened). Mac only; validation, nothing fitted: the launch
ratio comes from the probe, the clock model from a governor-response probe.

v1 = the frozen setup (clock="fast"). v2 = launch_us x the measured deep_real / shallow ratio, plus the
clock mode where the box's CPU clock varies (here: the schedutil data, with mig4's clock model).
  A. Vicuna-7B run 17 schedutil blocks 1+4 (mig3), 4 pool-free pairs; set mig4: v2 with the clock mode
  B. Vicuna-7B run 17 max blocks 2+3 (mig3), same pairs; set mig4: v2 without (performance governor)
  C. Mistral-7B Run B steps 1-3 + 3b (mig5); set mig5: v2 without (performance governor)
Pick = the version's optimiser pick (exact search, as the freeze), looked up in the measured list.

Rule (fixed 2026-11-29, before any S data): v2 becomes S1's primary if, on each of A, B and C, it puts
at least as many pairs in the 2% group as v1, with a worst regret no higher than v1's + 0.5 points,
and more pairs in the group, or a lower median, on at least one. Otherwise v1 stays primary. A probe
whose queue stayed deep in < 90% of stacks, or an optimiser pick absent from a data set, means v1.

    PYTHONPATH=<pulplib> .venv/bin/python wip/ilp_v2_validate.py
"""
import csv
import glob
import json
import os
import statistics as st
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "mig_pp", "milp"), REPO, os.path.join(REPO, "tests")]
import graph_placement as g  # noqa: E402
import runb_lists as rl  # noqa: E402
import s1_freeze  # noqa: E402
from test_frozen_picks import config  # noqa: E402

L = os.path.expanduser("~/Desktop/AP/logs/")


def run17(blocks, cond):
    R = L + "mig3_run17c"
    runs = {}
    for line in open(f"{R}/investigation_runs.txt"):
        if line.startswith("#") or not line.strip():
            continue
        step, d = line.split()[:2]
        f = glob.glob(f"{R}/{d}/gpu0/*/mig_benchmark_results.csv")
        if f:
            with open(f[0]) as fh:
                runs[step] = {tuple(json.loads(r["split"])): float(r["total_latency_ms"])
                              for r in csv.DictReader(fh) if r["status"] == "ok"}
    out = {}
    for b, mb in [(8, 4), (16, 8), (16, 4), (8, 2)]:
        a, c = (runs[f"clock_blk0{k}_{cond}_b{b}_mb{mb}"] for k in blocks)
        out[(b, mb)] = {s: (a[s] + c[s]) / 2 for s in a if s in c}
    return out


def score(meas, cfg):
    """The optimiser's own pick (exact search over the whole feasible space, as the freeze) looked up in
    the measured list; a pick the data does not hold is reported, never replaced by another split."""
    regs, missing = [], []
    for pair, m in meas.items():
        pick, _ = g.optimize_placement(cfg, *pair)
        pick = tuple(int(x) for x in pick)
        if pick not in m:
            missing.append(f"{pair} {list(pick)}")
            continue
        regs.append(100 * (m[pick] / min(m.values()) - 1))
    return dict(n=sum(r <= 2 for r in regs), of=len(meas), median=st.median(regs) if regs else float("nan"),
                worst=max(regs) if regs else float("nan"), regs=regs, missing=missing)


def main(config_=None):
    CONFIG = config_ or dict(
        launch_json="~/Desktop/AP/logs/s1_probes/probes_s1_launch/constants_launch_v72.json",
        launch_method="deep_real",
    )
    c = CONFIG
    ratio, deep_ok = s1_freeze.launch_ratio(c["launch_json"], c["launch_method"])
    if deep_ok is None or deep_ok < s1_freeze.DEEP_OK_MIN:
        print(f"probe v7.2 inconclusive: queue deep in {deep_ok} of stacks (< {s1_freeze.DEEP_OK_MIN})")
        print("\nRULE: inconclusive probe: v1 stays primary")
        return False
    mis = rl.merge(*[rl.load(L + e) for e in ["mig5_p3_runB_step1", "mig5_p3_runB_step2", "mig5_p3_runB_step3",
                                              "mig5_p3_runB_step3b"]])
    sets = {
        "A Vicuna schedutil": (run17((1, 4), "default"), "mig4", "vicuna_7b", True),
        "B Vicuna max": (run17((2, 3), "max"), "mig4", "vicuna_7b", False),
        "C Mistral Run B": ({p: {s: st.median(v) for s, v in d.items()} for p, d in mis.items()}, "mig5", "mistral_7b", False),
    }
    print(f"measured launch ratio ({c['launch_method']} / shallow): {ratio:.3f}")
    ok, better = True, False
    for name, (meas, pset, model, clock_varies) in sets.items():
        v1 = dict(config(pset, "live"), model=model)
        v2 = dict(v1, constants=dict(v1["constants"], launch_us=v1["constants"]["launch_us"] * ratio))
        if clock_varies:
            v2["clock"] = "schedutil"
        r1, r2 = score(meas, v1), score(meas, v2)
        for tag, r in (("v1", r1), ("v2", r2)):
            print(f"  {name:20} {tag}: {r['n']}/{r['of']} in the 2% group, median {r['median']:.2f}%, worst {r['worst']:.2f}%"
                  f"  | {' '.join(f'{x:.1f}' for x in r['regs'])}"
                  + (f"  | NOT MEASURED: {', '.join(r['missing'])}" if r["missing"] else ""))
        ok &= not r1["missing"] and not r2["missing"]  # an unmeasured pick cannot promote v2
        ok &= r2["n"] >= r1["n"] and r2["worst"] <= r1["worst"] + 0.5
        better |= r2["n"] > r1["n"] or r2["median"] < r1["median"]
    verdict = ok and better
    print(f"\nRULE: v2 {'PASSES: set primary="v2" in s1_freeze.py' if verdict else 'does not pass: v1 stays primary'}")
    return verdict


if __name__ == "__main__":
    main()
