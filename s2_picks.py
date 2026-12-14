"""S2 pick generator: the control-1, control-2 and v1.1 picks for Qwen2.5-14B's 6 fresh pairs, from
the S2 probe set, written as the picks.json that `s2_lists.py --picks` reads.

The sealed pre-registration (SCORING.md, "Controls: four versions, not two") scores four versions.
Frozen v1's picks are hardcoded in s2_lists.py -- they were fixed on 2026-12-02 and are not
recomputed here. The other three all come from the SAME S2 probe output and differ only in how the
boundary gap is read out of it:

  | version  | divisor                | gap points        |
  | control1 | kernels_all (old, incl. Memcpy/Memset) | 1, 8, 32          |
  | control2 | kernels (compute, fixed)               | 1, 8, 32          |
  | v1.1     | kernels (compute, fixed)               | 1, 2, 4, 8, 16, 32 |

control1 -> control2 isolates the divisor fix; control2 -> v1.1 isolates the added gap points. Both
controls are re-derived from the probe's own recorded `kernels` / `kernels_all` / span, so neither
costs GPU time. Everything else is v1's: clock="fast", gap_mode="live", no pool term, exact search,
>= 1 layer per rank, samples 8, seq_len 64, max_new_tokens 512.

All 6 pairs run on GPU 2 (s2_lists.LANE_JOBS), so picks are computed on GPU 2's probe set only.

On the box, after `s_study.sh probes`:

    PYTHONPATH=<pulplib> .venv/bin/python s2_picks.py --probes ~/.../probes_s2_gpu2 --out picks.json
    python3 s2_lists.py --picks picks.json

Needs PuLP < 3 (as the ILP tests). Never reads a benchmark result.
"""

import argparse
import copy
import csv
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "mig_pp", "milp"), HERE]
import graph_placement as g  # noqa: E402
import memory_limits  # noqa: E402
import probe_constants  # noqa: E402
import s2_lists  # noqa: E402

SLICE_GB = [40, 20, 10, 10]
LAUNCH_KERNELS = 40  # launch_us is per kernel; the graph multiplies it by the layer's 40 kernels
V1_GAP_MB = (1, 8, 32)  # the points v1 measured; control 1 and 2 see only these

# divisor, gap points -- the only two things that separate the three versions
VERSIONS = {
    "control1": ("kernels_all", V1_GAP_MB),
    "control2": ("kernels", V1_GAP_MB),
    "v11": ("kernels", None),  # None = every point the probe measured
}


def regap(consts, divisor, keep_mb):
    """A copy of the set with every slice's boundary_gap re-derived under one divisor convention and
    restricted to keep_mb. The per-kernel rate is (span - kernel sum) / divisor, exactly as the probe
    computes it, so this reproduces what the probe WOULD have recorded with that convention."""
    out = copy.deepcopy(consts)
    for gb, p in out["slices"].items():
        gap = p.get("boundary_gap")
        if not gap:
            raise SystemExit(f"{consts.get('source')}: {gb}GB has no boundary_gap; cannot build controls")
        new = {}
        for mb, r in gap.items():
            if keep_mb is not None and int(mb) not in keep_mb:
                continue
            if divisor not in r:
                raise SystemExit(f"{consts.get('source')}: {gb}GB mb {mb} has no {divisor!r}; this probe "
                                 f"predates the 2026-12-13 count fix and cannot produce the controls")
            n = r[divisor]
            if not n:
                raise SystemExit(f"{consts.get('source')}: {gb}GB mb {mb} has {divisor} = {n}")
            rr = dict(r)
            for mode in ("queued", "live"):
                rr[f"gap_{mode}_us_per_kernel"] = (r[f"span_{mode}_us"] - r["kernel_us"]) / n
            new[mb] = rr
        missing = [m for m in (keep_mb or ()) if str(m) not in new]
        if missing:  # a silently shorter curve would be interpolated over, not reported
            raise SystemExit(f"{consts.get('source')}: {gb}GB is missing gap points {missing}, which "
                             f"this version needs measured; nothing written")
        p["boundary_gap"] = new
    return out


def config_for(consts, model, gap_mode="live"):
    """v1's frozen configuration (SCORING.md), on whichever probe set is passed in."""
    c = {k: v for k, v in consts.items() if not k.startswith(("recv_copy_pool", "pool_"))}  # 1 thread: no pool
    c["gap_mode"] = gap_mode
    return dict(model=model, slice_gb=SLICE_GB, card="A100-80GB", seq_len=s2_lists.SEQ_LEN,
                max_new_tokens=s2_lists.MAX_NEW, samples=8, min_last_rank_layers=1, clock="fast",
                constants=c)


def picks_for(consts, model, pairs, gap_mode="live"):
    """{"24,8": [33, 10, 4, 1], ...} -- the keys s2_lists.py --picks expects."""
    out = {}
    for b, mb in pairs:
        cfg = config_for(consts, model, gap_mode)
        split, _ = g.optimize_placement(cfg, b, mb)
        out[f"{b},{mb}"] = [int(x) for x in split]
    return out


def launch_from_run(run_dir, gpu, model="vicuna_13b", pair="16_4"):
    """CPU launch, us per kernel, measured inside the running pipeline on one GPU (s_study.sh launch,
    trace_bench.py). Decode steps only; the median within each rank, then the median of the 4 ranks,
    over the probe's 40 kernels per layer. -> (us per kernel, {rank: ms per layer})"""
    b, mb = pair.split("_")
    ranks = {}
    for f in glob.glob(os.path.join(os.path.expanduser(run_dir), f"gpu{gpu}", f"*_{model}", "layer_latency_rank*.csv")):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if int(r["step"]) >= 1 and (r["batch"], r["mb"]) == (b, mb):
                    ranks.setdefault(int(r["rank"]), []).append(float(r["cpu_launch_ms"]))
    if sorted(ranks) != [0, 1, 2, 3]:
        raise SystemExit(f"{run_dir}: GPU {gpu} {model} ({b},{mb}) has launch times for ranks {sorted(ranks)}, want 0-3")
    med = {r: statistics.median(v) for r, v in sorted(ranks.items())}
    return statistics.median(med.values()) * 1000 / LAUNCH_KERNELS, med


def check(all_picks, model, pairs):
    """Every pick has 4 ranks, the model's layers, >= 1 per rank, and fits at its pair. s2_lists.py
    checks this too; failing here means nothing is written, so a bad set never reaches the box list."""
    shape = memory_limits.REFERENCE_SHAPES[model]
    mm = memory_limits.MemoryModel(shape, s2_lists.SEQ_LEN, s2_lists.MAX_NEW)
    bad = []
    for name, d in all_picks.items():
        for b, mb in pairs:
            s = d.get(f"{b},{mb}")
            if not s or len(s) != 4 or sum(s) != shape["L"] or min(s) < 1 or mm.oom_ranks(list(s), b, mb, SLICE_GB):
                bad.append(f"{name} ({b},{mb}) {s}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True, help="the S2 probe folder of the GPU the pairs run on "
                                                    "(GPU 2: probes_s2_gpu2)")
    ap.add_argument("--out", default=os.path.join(HERE, "picks.json"))
    ap.add_argument("--launch-run", help="run directory of `s_study.sh launch`: adds v1.2 (v1.1 with "
                                         "launch_us measured inside the pipeline and the queued gap)")
    ap.add_argument("--gpu", type=int, default=2, help="the GPU the pairs run on (default 2)")
    a = ap.parse_args()

    base = probe_constants.from_probes(a.probes, expect_slices=probe_constants.SXM4_SLICES)
    model, pairs = s2_lists.MODEL, s2_lists.PAIRS

    out = {}
    for name, (divisor, keep) in VERSIONS.items():
        out[name] = picks_for(regap(base, divisor, keep), model, pairs)

    if a.launch_run:
        us, ranks = launch_from_run(a.launch_run, a.gpu)
        c = regap(base, "kernels", None)
        print(f"v1.2 launch: {us:.2f} us per kernel in the pipeline (probe {c['launch_us']:.2f}, "
              f"ratio {us / c['launch_us']:.3f}); ms per layer by rank {ranks}")
        c["launch_us"] = us
        # "queued" = the GPU's own gap. The live gap also holds the wait for the CPU's launches, which the
        # graph already charges through Lc, so on the 40GB slice launch was counted twice.
        out["v12"] = picks_for(c, model, pairs, gap_mode="queued")

    bad = check(out, model, pairs)
    if bad:
        raise SystemExit("NO PICKS WRITTEN, picks outside the space:\n  " + "\n  ".join(bad))

    print(f"probe set: {a.probes}\n")
    print(f"{'pair':9} {'v1 (frozen)':16} {'control1':16} {'control2':16} {'v1.1':16}"
          + (f" {'v1.2':16}" if "v12" in out else ""))
    for b, mb in pairs:
        k = f"{b},{mb}"
        row = f"({b:2d},{mb:2d})  {str(s2_lists.V1[(b, mb)]):16}"
        for name in out:
            row += f" {str(out[name][k]):16}"
        print(row)
    distinct = {tuple(s) for d in out.values() for s in d.values()}
    print(f"\n{len(distinct)} distinct splits across the computed versions "
          f"(only distinct picks cost benchmark time)")

    with open(a.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"\nwrote {a.out}\nnext:  python3 s2_lists.py --picks {a.out}")


if __name__ == "__main__":
    main()
