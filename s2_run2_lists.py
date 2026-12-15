"""Writes s2_run2_split_order.py: run 2 of S2 (Tue 2026-12-15), everything after run 1, to the end of
the lease. Run on the Mac after run 1 (`s_study.sh fresh24`) is exported to ~/Desktop/AP/logs/s2_fresh24.

Four parts, most important first. Every lane runs all its `confirm` jobs, then `moves`, then `s1gap`,
then `s1rep`, so a --stop-at cuts the least important work:

  confirm  Mistral-24B (24,2) first on GPU 0 (its first and only run: run 1 left it out; its list is
           every pick plus the one-layer moves of v1, v1.1 and v1.2's picks). Then, per run-1 pair:
           a second run of every version's pick (v1, control 1, control 2, v1.1, v1.2, GPipe) and
           of run 1's 3% group, plus any run-1 split that has no ok row (failed or never reached).
  moves    The fresh pairs' neighbourhoods run 1 did not hold: one-layer moves and the rank 2 <-> 3
           swap of the v1.2 and v1.1 picks, then of run 1's measured best.
  s1gap    S1 pairs: v1.2's pick where S1 never measured it, then the unmeasured one-layer moves of
           v1.2's pick and of S1's measured best. v1.2's S1 picks are computed here, on the S2 probe set
           and launch value of the GPU S1 measured the pair on.
  s1rep    The S1 repeats (stage C, s1_stageC_lists.lists_for): a second run of S1's 3% group, the
           baselines and the v1 / GPipe picks, where S1 has fewer than two runs. Always on the GPU S1
           measured the pair on (never moved: the point is a comparable second run), cheapest pair
           first. Added 2026-12-15 00:30 EST (user): run 1 finished early, so run 2 would idle from
           ~07:00-10:00 to the 14:15 stop; this fills that time in the same run and the same export.

Each pair runs on the GPU it was measured on before (run 1's GPU, or S1's), with one exception: an
S1-gap pair that would push its lane past budget_h (the --stop-at) moves to the lane that ends first,
with S1's best split re-measured on the new GPU as its first split (the anchor), so the new splits are
compared within one GPU. That is how Mistral's S1 tail (GPU 3) reaches the idle lanes. Measured latencies decide
WHICH splits run and size the lanes; no constant and no pick comes from them.

Without the run-1 export it prints what it can (s1gap, the pick moves) and writes nothing.

    PYTHONPATH=<pulplib> .venv/bin/python s2_run2_lists.py
"""
import datetime as dt
import glob
import os
import pprint
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "mig_pp", "milp"), HERE]
import memory_limits as ml  # noqa: E402
import probe_constants  # noqa: E402
import s1_lists  # noqa: E402
import s1_stageC_lists as stc  # noqa: E402
import s2_combined_lists as combined  # noqa: E402
import s2_fresh24_lists as f24  # noqa: E402
import s2_fresh24_split_order as run1  # noqa: E402
import s2_lists  # noqa: E402
import s2_picks  # noqa: E402

PARTS_ORDER = ("confirm", "moves", "s1gap", "s1rep")
GROUP = 1.03  # the 3% group: within 3% of the pair's best measured median
FIRST = ("mistral_24b", (24, 2))  # left out of run 1; first job of run 2, on GPU 0
NAMES = ("v1", "control1", "control2", "v11", "v12", "gpipe")


def fits_for(model):
    mm = ml.MemoryModel(ml.REFERENCE_SHAPES[model], s2_lists.SEQ_LEN, s2_lists.MAX_NEW)
    layers = ml.REFERENCE_SHAPES[model]["L"]

    def fits(s, pair):
        return len(s) == 4 and sum(s) == layers and min(s) >= 1 and not mm.oom_ranks(list(s), *pair, f24.GB)
    return fits


def fresh_gpu(model, pair):
    return f24.MOVED.get((model, pair), f24.HOME[model])


def add_unique(out, splits, skip=()):
    for s in splits:
        s = tuple(s)
        if s not in out and s not in skip:
            out.append(s)


def confirm_part(measured):
    """{(model, pair): [split]} -- second runs of run 1, plus Mistral (24,2)'s first run."""
    out = {}
    model, pair = FIRST
    fits = fits_for(model)
    p = run1.PICKS[model][pair]
    lst = []
    add_unique(lst, [p[n] for n in NAMES])
    for n in ("v1", "v12", "v11"):
        add_unique(lst, [s for s in s2_lists.neighbours(p[n]) if fits(s, pair)])
    layers = ml.REFERENCE_SHAPES[model]["L"]
    mem = tuple(layers * w // 8 for w in (4, 2, 1, 1))
    if fits(mem, pair):
        add_unique(lst, [mem])
    out[FIRST] = lst
    for model, pairs in run1.ALL.items():
        for pair, listed in pairs.items():
            m = measured.get((model, pair), {}).get("splits", {})
            med = {s: statistics.median(v) for s, v in m.items()}
            lst = []
            add_unique(lst, [run1.PICKS[model][pair][n] for n in NAMES])
            if med:
                best = min(med.values())
                add_unique(lst, sorted((s for s, v in med.items() if v <= best * GROUP), key=med.get))
            add_unique(lst, [s for s in listed if tuple(s) not in med])  # failed or never reached
            out[(model, pair)] = lst
    return out


def moves_part(measured, confirm):
    """{(model, pair): [split]} -- unmeasured moves of the v1.2 / v1.1 picks and of run 1's best."""
    out = {}
    for model, pairs in run1.PICKS.items():
        fits = fits_for(model)
        for pair, p in pairs.items():
            have = [tuple(s) for s in run1.ALL.get(model, {}).get(pair, [])] + confirm.get((model, pair), [])
            cand = s2_lists.neighbours(p["v12"]) + s2_lists.neighbours(p["v11"])
            m = measured.get((model, pair), {}).get("splits", {})
            if m:
                best = min(m, key=lambda s: statistics.median(m[s]))
                cand += s2_lists.neighbours(best)
            lst = []
            add_unique(lst, [s for s in cand if fits(s, pair)], skip=have)
            if lst:
                out[(model, pair)] = lst
    return out


def v12_pick(s2set, launch_us, model, pair):
    """v1.2 exactly as s2_fresh24_lists.py computes it: fixed divisor, every gap point, queued gap,
    launch measured inside the pipeline on that GPU."""
    c = s2_picks.regap(s2set, "kernels", None)
    c["launch_us"] = launch_us
    return tuple(s2_picks.picks_for(c, model, [pair], gap_mode="queued")[f"{pair[0]},{pair[1]}"])


def s1gap_part(s1data, where, s2sets, launch):
    """({(model, pair): [split]}, {model: {pair: v1.2 pick}}, {(model, pair): gpu}, {(model, pair): S1 best},
    {model: {pair: v1.2 pick S1 never measured}})."""
    out, picks, gpus, bests, never = {}, {}, {}, {}, {}
    for model in f24.HOME:
        fits = fits_for(model)
        for pair, splits in sorted(s1data.get(model, {}).items()):
            gpu = where[model][pair]
            med = {tuple(stc.parse_split(s)): statistics.median(v) for s, v in splits.items()}
            best = min(med, key=med.get)
            pick = v12_pick(s2sets[gpu], launch[gpu], model, pair)
            picks.setdefault(model, {})[pair] = list(pick)
            if pick not in med:
                never.setdefault(model, {})[pair] = list(pick)
            lst = []
            add_unique(lst, [s for s in [pick] + s2_lists.neighbours(pick) + s2_lists.neighbours(best)
                             if fits(s, pair)], skip=med)
            if lst:
                out[(model, pair)] = lst
                gpus[(model, pair)] = gpu
                bests[(model, pair)] = best
    return out, picks, gpus, bests, never


def spill(lanes, budget_h):
    """[gpu per job] for the s1gap jobs. lanes: [hours before s1gap] per GPU; jobs come in as
    (home gpu, hours at home, hours with the anchor) in priority order. A job stays home unless that
    pushes its lane past budget_h and another lane would end earlier with it (anchor included);
    then it goes to the lane that ends first. Every job is placed: a stop cuts the tails."""
    t = list(lanes)

    def place(jobs):
        out = []
        for home, h, h_moved in jobs:
            g = home
            if t[home] + h > budget_h:
                other = min((x for x in range(len(t)) if x != home), key=lambda x: t[x])
                if t[other] + h_moved < t[home] + h:
                    g = other
            t[g] += h if g == home else h_moved
            out.append(g)
        return out
    return place


def main(**override):  # override: the tests point it at a fake export and a scratch output
    CONFIG = dict(
        s2="~/Desktop/AP/logs/s2_launch",  # S2 probes (probes_s1_gpu0..3) and the launch run
        fresh24="~/Desktop/AP/logs/s2_fresh24",  # run 1's export
        s1_runs="~/Desktop/AP/logs",  # S1 exports: which S1 splits exist, and lane sizing
        out=os.path.join(HERE, "s2_run2_split_order.py"),
        start="2026-12-15 00:50",  # US Eastern, when run 2 starts: the printed end times
        budget_h=13.4,  # start to the --stop-at (Tue 14:15 EST); only decides which S1-gap pairs move
    )
    c = {**CONFIG, **override}
    root = os.path.expanduser(c["s2"])
    launch_run, = glob.glob(os.path.join(root, "runs", "*"))
    s2sets = [probe_constants.from_probes(f"{root}/probes_s1_gpu{i}", expect_slices=probe_constants.SXM4_SLICES)
              for i in range(4)]
    launch = [s2_picks.launch_from_run(launch_run, i)[0] for i in range(4)]
    s1data, where, _ = stc.read_s1(os.path.expanduser(c["s1_runs"]))
    medians = combined.read_medians(c["s1_runs"])

    runs = glob.glob(os.path.join(os.path.expanduser(c["fresh24"]), "runs", "*"))
    preview = not runs
    run1_dir = None if preview else s1_lists.resolve_run(os.path.join(c["fresh24"], "runs", "*"))
    measured = {} if preview else s1_lists.read_run(run1_dir)
    if not preview:
        missing = [(m, p) for m, d in run1.ALL.items() for p in d if (m, p) not in measured]
        if missing:
            print(f"NOTE: run 1 has no rows for {len(missing)} pairs, their whole list goes in confirm: {missing}")

    parts = {"confirm": confirm_part(measured)}
    parts["moves"] = moves_part(measured, parts["confirm"])
    parts["s1gap"], s1_v12, s1_gpu, s1_best, s1_never = s1gap_part(s1data, where, s2sets, launch)
    import s1_picks
    rep, _ = stc.lists_for(s1data, {"GRAPH": s1_picks.GRAPH, "GPIPE": s1_picks.GPIPE})
    parts["s1rep"] = {(m, p): [tuple(x) for x in sp] for m, d in rep.items() for p, sp in d.items() if sp}

    def sec(model, pair, part):
        e = measured.get((model, pair), {})
        if part in ("confirm", "moves") and e.get("sec"):
            return e["sec"]  # run 1's own wall time per config, overhead included
        return combined.estimate_s(model, pair, medians) + combined.OVERHEAD_S[model]

    jobs = [[] for _ in range(4)]
    hours = [0.0] * 4
    for part in PARTS_ORDER:
        keys = list(parts[part])
        if part == "s1rep":  # on S1's GPU, never moved; cheapest pair first
            keys.sort(key=lambda k: len(parts[part][k]) * sec(*k, part))
            for k in keys:
                g = where[k[0]][k[1]]
                jobs[g].append((k[0], k[1], part))
                hours[g] += len(parts[part][k]) * sec(*k, part) / 3600
            continue
        if part == "s1gap":  # pairs whose v1.2 pick S1 never measured first, then cheapest first
            keys.sort(key=lambda k: (k[1] not in s1_never.get(k[0], {}),
                                     len(parts[part][k]) * sec(*k, part)))
        else:  # run 1's lane order; Mistral (24,2) first
            order = {j: i for lane in run1.LANE_JOBS for i, j in enumerate(lane)}
            keys.sort(key=lambda k: (k != FIRST, order.get(k, -1)))
        if part != "s1gap":
            for k in keys:
                g = fresh_gpu(*k)
                jobs[g].append((k[0], k[1], part))
                hours[g] += len(parts[part][k]) * sec(*k, part) / 3600
            continue
        # S1 gaps: a lane that would run past the stop hands its tail to the lane that ends first.
        # A moved pair re-measures S1's best on its new GPU first (the anchor), so its new splits are
        # compared with a split measured on the same GPU, not with S1's GPU.
        each = [(s1_gpu[k], len(parts[part][k]) * sec(*k, part) / 3600,
                 (len(parts[part][k]) + 1) * sec(*k, part) / 3600) for k in keys]
        for k, g in zip(keys, spill(hours, c["budget_h"])(each)):
            if g != s1_gpu[k]:
                parts[part][k] = [tuple(s1_best[k])] + parts[part][k]
                print(f"s1gap {k[0]} {k[1]}: GPU {s1_gpu[k]} -> GPU {g} (+ anchor {list(s1_best[k])})")
            jobs[g].append((k[0], k[1], part))

    start = dt.datetime.strptime(c["start"], "%Y-%m-%d %H:%M")
    print(("PREVIEW (no run-1 export at %s): confirm and the best-moves are incomplete, nothing written\n"
           % c["fresh24"]) if preview else "")
    for gpu, lane in enumerate(jobs):
        t = 0.0
        line = []
        for part in PARTS_ORDER:
            n = sum(len(parts[part][(m, p)]) for m, p, q in lane if q == part)
            h = sum(len(parts[part][(m, p)]) * sec(m, p, part) for m, p, q in lane if q == part) / 3600
            t += h
            line.append(f"{part} {n} cfg {h:.2f} h (ends {(start + dt.timedelta(hours=t)):%a %H:%M})")
        print(f"GPU {gpu}: " + " | ".join(line))
    print("v1.2 S1 picks S1 never measured (first in s1gap):", s1_never)
    if preview:
        return

    out = {part: {} for part in PARTS_ORDER}
    for part in PARTS_ORDER:
        for (m, p), s in parts[part].items():
            out[part].setdefault(m, {})[p] = [list(x) for x in s]
    all_splits = {}
    for part in PARTS_ORDER:
        for m, d in out[part].items():
            for p, s in d.items():
                lst = all_splits.setdefault(m, {}).setdefault(p, [])
                lst.extend(x for x in s if x not in lst)
    with open(c["out"], "w") as f:
        f.write('"""S2 run 2, written by s2_run2_lists.py. LANE_JOBS entries are (model, pair, part); a lane\n'
                "runs all its confirm jobs, then moves, then s1gap. PICKS: run 1's frozen picks; S1_V12:\n"
                'v1.2\'s picks on the S1 pairs (S2 probes and launch, on each pair\'s S1 GPU)."""\n\n')
        # s_study.sh run2 refuses a module without these two, or whose RUN1 is not the box's last
        # fresh24 run: a stale module (the retired combined plan, or a build from another export)
        f.write(f"BUILT_BY = 's2_run2_lists.py'\nRUN1 = {os.path.basename(run1_dir)!r}\n\n")
        # lane names = each GPU's home model (GPU 0's first job is Mistral, which is not its name)
        f.write(f"LANES = {list(f24.HOME)!r}\n\n")
        f.write(f"LANE_JOBS = {pprint.pformat(jobs, width=110)}\n\n")
        f.write(f"PARTS = {pprint.pformat(out, width=110, compact=True)}\n\n")
        f.write(f"ALL = {pprint.pformat(all_splits, width=110, compact=True)}\n\n")
        f.write(f"PICKS = {pprint.pformat(run1.PICKS, width=110)}\n\n")
        f.write(f"S1_V12 = {pprint.pformat(s1_v12, width=110, compact=True)}\n")
    print("configs per lane:", [sum(len(out[q][m][p]) for m, p, q in lane) for lane in jobs], "->", c["out"])


if __name__ == "__main__":
    main()
