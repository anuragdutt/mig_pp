"""RETIRED 2026-12-14: its run 1 / run 2 modules are gone (s2_fresh24_lists.py and s2_run2_lists.py
replace the plan); --check no longer applies. Kept for read_medians, estimate_s and OVERHEAD_S, which
those two import.

S2 combined stage: GPU 2 runs Qwen2.5-14B's fresh pairs while GPUs 0, 1 and 3 run their share of
stage C, instead of sitting idle waiting for GPU 2 to finish.

Why this module exists. s_study.sh takes a lock and refuses to start when any run_parallel.sh is
live, so two stages cannot run side by side -- one stage owns all four lanes. Running `freshpair`
and then `stageC` therefore leaves GPUs 0, 1 and 3 doing nothing for the ~6 h GPU 2 spends on the
fresh pairs and their confirmation: about 19 idle GPU-hours out of a 23.5 h lease. The split-module
format already allows a different job list per lane, so one module can carry both kinds of work.

What it does NOT change:
  - Which GPU anything runs on. The fresh pairs stay on GPU 2 (SCORING.md's sealed v1 picks for Qwen
    are GPU 2's, and at (24,8) the pick differs by GPU), and every stage C pair stays on the GPU S1
    measured it on, or the second measurement is not comparable with the first.
  - What is measured. The splits are exactly the two modules' own lists, merged, not rebuilt.
  - Run order within a lane. Each lane keeps its source module's order, so --stop-at still cuts the
    cheapest-last tail.

GPU 2's own stage C work is NOT included: it runs after the fresh pairs and their confirmation, in
the ordinary `stageC` stage. This module is the first half of the lease, not the whole of it.

One condition does change and it is worth naming: during the fresh pairs GPU 2's neighbouring cards
are now busy rather than idle. That is closer to S1 (where all four lanes ran together) than an
idle-neighbour run would be, but it is a difference from the plan as sealed, so it is recorded here.

    python3 s2_combined_lists.py
    ./s_study.sh combined
"""

import argparse
import collections
import csv
import glob
import importlib
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FRESH_GPU = 2  # the lane the fresh pairs own; every other lane takes stage C work

# Per-config overhead above the measured run time, from the S1 logs (load, warmup, teardown).
OVERHEAD_S = {"vicuna_13b": 74.3, "llama_13b": 71.6, "qwen_14b": 92.2, "mistral_24b": 143.2}
CONFIRM_H = 0.8  # the fresh-pair confirmation, which run 2 carries on FRESH_GPU


def merge(fresh, stagec, fresh_gpu=FRESH_GPU):
    """(ALL, LANE_JOBS, report). Lane fresh_gpu comes from the fresh-pair module, every other lane
    from stage C. A lane is never fed from both: GPU 2's stage C work waits for the stageC stage."""
    n = len(stagec.LANES)
    if len(fresh.LANE_JOBS) < n or len(stagec.LANE_JOBS) < n:
        raise SystemExit(f"lane count mismatch: stage C has {n} lanes, fresh-pair module "
                         f"{len(fresh.LANE_JOBS)}, stage C jobs {len(stagec.LANE_JOBS)}")

    jobs, all_splits, report = [], {}, []
    for gpu in range(n):
        src, name = (fresh, "fresh pairs") if gpu == fresh_gpu else (stagec, "stage C")
        lane = list(src.LANE_JOBS[gpu])
        for model, pair in lane:
            all_splits.setdefault(model, {})[pair] = list(src.ALL[model][pair])
        jobs.append(lane)
        report.append((gpu, name, lane, sum(len(src.ALL[m][p]) for m, p in lane)))

    # a pair must not come from two modules with different split lists: the second write would win
    # silently and the lane would measure a list its source module never had
    seen = {}
    for gpu, _, lane, _ in report:
        for model, pair in lane:
            if (model, pair) in seen and seen[(model, pair)] != gpu:
                raise SystemExit(f"{model} {pair} is scheduled on both GPU {seen[(model, pair)]} "
                                 f"and GPU {gpu}; a pair belongs to one lane")
            seen[(model, pair)] = gpu
    return all_splits, jobs, report


def stale_against(path, want_splits, want_jobs):
    """Why the module on disk differs from the lists just built from the source modules, or [].

    The run modules are SNAPSHOTS. Rebuilding the fresh-pair list after the probe (s2_lists.py
    --picks, which is the point of the probe) leaves them carrying the pre-probe list: the stage
    then measures v1's picks and none of the other three versions', and every other check passes
    because the snapshot is internally consistent (review 2026-12-14, reproduced: the fresh list
    went 89 -> 158 configs while the merged module stayed at 89, losing 14 distinct picks)."""
    if not os.path.exists(path):
        return [f"{os.path.basename(path)} does not exist yet"]
    ns = {}
    with open(path) as f:
        exec(compile(f.read(), path, "exec"), ns)
    out = []
    if len(ns.get("LANE_JOBS", [])) != len(want_jobs):
        return [f"has {len(ns.get('LANE_JOBS', []))} lanes, the source modules now give {len(want_jobs)}"]
    for gpu, want in enumerate(want_jobs):
        got = [(m, tuple(p)) for m, p in ns["LANE_JOBS"][gpu]]
        if [(m, tuple(p)) for m, p in want] != got:
            out.append(f"GPU {gpu}: lane has {len(got)} pairs, the source modules now give {len(want)}")
            continue
        for model, pair in want:
            a, b = list(want_splits[model][pair]), list(ns["ALL"][model][pair])
            if a != b:
                out.append(f"GPU {gpu} {model} {pair}: {len(b)} splits here, {len(a)} in the source module")
    return out


def add_confirmation(all_splits, jobs, report, confirm_mod, fresh_gpu=FRESH_GPU):
    """Put the confirmation's jobs at the FRONT of run 2's FRESH_GPU lane.

    Run 2 budgeted CONFIRM_H for the confirmation but carried none of its jobs, so the stage would
    have run GPU 2's stage C and silently skipped the second measurement the pre-registration
    requires -- and the freshness gate passed, because the module was consistent with the two
    source modules it did know about (review 2026-12-14).

    First in the lane, not last: the confirmation is the one result of this lease that cannot be
    re-run later, so --stop-at must cut stage C rather than it. A pair the confirmation and stage C
    both name keeps both entries -- they are different split lists, and run_parallel schedules a
    job per (model, pair) entry in lane order."""
    lane = []
    for gpu, jlane in enumerate(confirm_mod.LANE_JOBS):
        if gpu != fresh_gpu:
            if jlane:
                raise SystemExit(f"the confirmation has work on GPU {gpu}, but the fresh pairs ran "
                                 f"on GPU {fresh_gpu}; a second measurement on another card is not "
                                 f"a repeat of the first")
            continue
        lane = [(m, tuple(p)) for m, p in jlane]

    if not lane:
        raise SystemExit("the confirmation module schedules nothing; rebuild it from run 1's "
                         "results (s2_confirm_lists.py) before building run 2")

    for model, pair in lane:
        if pair in {q for _, q in jobs[fresh_gpu]}:
            raise SystemExit(f"confirmation pair {model} {pair} is already in run 2's GPU "
                             f"{fresh_gpu} lane; the two lists would overwrite each other")
        all_splits.setdefault(model, {})[pair] = list(confirm_mod.ALL[model][pair])

    jobs[fresh_gpu] = lane + jobs[fresh_gpu]
    n = sum(len(confirm_mod.ALL[m][p]) for m, p in lane)
    report[fresh_gpu] = (fresh_gpu, "confirmation + stage C", jobs[fresh_gpu],
                         report[fresh_gpu][3] + n)
    return n


def load_module(path):
    """The LANES / ALL / LANE_JOBS of a written module, without importing it by name."""
    ns = {}
    with open(path) as f:
        exec(compile(f.read(), path, "exec"), ns)
    return ns


def check_against_sources(path1, path2, fresh, stagec, confirm=None, fresh_gpu=FRESH_GPU):
    """Why the two run modules no longer match their source modules, or [].

    This runs on the BOX, as s_study.sh's pre-launch gate, so it must not need the S1 exports: how
    the stage C work was divided between the runs is a Mac decision already baked into the modules.
    The division is therefore read back from the modules and only two things are checked --
    together the lanes still cover each source module's work exactly once, and every split list
    still matches its source. That catches the case the gate exists for: s2_lists.py --picks
    rebuilds the fresh-pair list after the probe (its whole purpose) and the run modules keep the
    pre-probe list, self-consistently, so every other check passes (review 2026-12-14: the fresh
    list went 89 -> 158 configs while the run modules stayed at 89, losing 14 distinct picks).
    """
    out = []
    mods = []
    for path in (path1, path2):
        if not os.path.exists(path):
            out.append(f"{os.path.basename(path)} does not exist yet")
        else:
            mods.append((path, load_module(path)))
    if out:
        return out

    fresh_pairs = {(m, tuple(p)) for lane in fresh.LANE_JOBS for m, p in lane}
    # Run 2's GPU 2 lane holds the confirmation's pairs as well, and they carry the SAME (model,
    # pair) keys as the fresh pairs with different split lists. Without the confirmation module the
    # gate cannot tell "run 2 carries the confirmation" from "run 1's list went stale", and reports
    # every confirmation pair as both wrong and duplicated.
    conf_pairs = ({(m, tuple(p)) for lane in confirm.LANE_JOBS for m, p in lane}
                  if confirm is not None else set())
    seen = collections.Counter()
    for path, ns in mods:
        is_run2 = path == path2
        name = os.path.basename(path)
        if len(ns.get("LANE_JOBS", [])) != len(stagec.LANE_JOBS):
            out.append(f"{name}: {len(ns.get('LANE_JOBS', []))} lanes, the sources give "
                       f"{len(stagec.LANE_JOBS)}")
            continue
        for gpu, lane in enumerate(ns["LANE_JOBS"]):
            counted = set()
            for model, pair in lane:
                key = (model, tuple(pair))
                # in run 2's fresh lane a repeated key is the confirmation, not a duplicate job
                if key in counted and is_run2 and gpu == fresh_gpu and key in conf_pairs:
                    continue
                counted.add(key)
                if is_run2 and gpu == fresh_gpu and key in conf_pairs:
                    src = confirm
                elif key in fresh_pairs:
                    src = fresh
                else:
                    src = stagec
                if src is not confirm:
                    seen[(gpu, key)] += 1
                label = ("the confirmation" if src is confirm else
                         "the fresh-pair" if src is fresh else "the stage C")
                if key not in {(m, tuple(p)) for m, p in src.LANE_JOBS[gpu]}:
                    out.append(f"{name} GPU {gpu}: {model} {tuple(pair)} is not that GPU's work "
                               f"in {label} module")
                    continue
                want = list(src.ALL[model][tuple(pair)])
                got = list(ns["ALL"][model][tuple(pair)])
                if want != got and not (is_run2 and gpu == fresh_gpu and key in conf_pairs
                                        and got == list(confirm.ALL[model][key[1]])):
                    out.append(f"{name} GPU {gpu} {model} {tuple(pair)}: {len(got)} splits here, "
                               f"{len(want)} in {label} module")

    # Run 2 must carry the confirmation. Checking only that the fresh-pair and stage C jobs are
    # present passes both ways of losing it: never rebuilding run 2 with --confirm (0 of its jobs
    # present), and rebuilding from a short confirmation list (some present). Either way the second
    # measurement the pre-registration requires is silently not taken, and run 2 is the last chance
    # to take it (review 2026-12-14).
    if confirm is not None:
        run2 = next((ns for path, ns in mods if path == path2), None)
        lane = [(m, tuple(p)) for m, p in run2["LANE_JOBS"][fresh_gpu]] if run2 else []
        for gpu, jlane in enumerate(confirm.LANE_JOBS):
            for model, pair in jlane:
                key = (model, tuple(pair))
                if gpu != fresh_gpu:
                    out.append(f"the confirmation has {model} {tuple(pair)} on GPU {gpu}, but the "
                               f"fresh pairs ran on GPU {fresh_gpu}")
                elif key not in lane:
                    out.append(f"{os.path.basename(path2)}: confirmation pair {model} "
                               f"{tuple(pair)} is missing; rebuild with "
                               f"--confirm s2_confirm_split_order")
                elif list(run2["ALL"][model][key[1]]) != list(confirm.ALL[model][key[1]]):
                    out.append(f"{os.path.basename(path2)}: confirmation pair {model} "
                               f"{tuple(pair)} does not hold the confirmation's splits")

    # every source job runs exactly once across the two runs
    for src, label in ((fresh, "fresh pair"), (stagec, "stage C")):
        for gpu, lane in enumerate(src.LANE_JOBS):
            for model, pair in lane:
                n = seen[(gpu, (model, tuple(pair)))]
                if n == 0:
                    out.append(f"{label} {model} {tuple(pair)} on GPU {gpu} is in neither run")
                elif n > 1:
                    out.append(f"{label} {model} {tuple(pair)} on GPU {gpu} is in {n} lanes")
    return out


def write_module(all_splits, jobs, lanes, path, report):
    with open(path, "w") as f:
        f.write('"""S2 combined splits, written by s2_combined_lists.py.\n\n'
                "GPU %d runs Qwen2.5-14B's fresh pairs; the other lanes run their stage C share at the\n"
                "same time instead of waiting. Splits, lanes and run order are the source modules' own:\n"
                "s2_freshpair_split_order.py and s1_stageC_split_order.py, merged, not rebuilt.\n"
                "GPU %d's own stage C work is not here -- it runs afterwards in the stageC stage.\n"
                % (FRESH_GPU, FRESH_GPU))
        for gpu, name, lane, n in report:
            f.write("  GPU %d: %s, %d pairs, %d configs\n" % (gpu, name, len(lane), n))
        f.write('"""\n\n')
        f.write("LANES = %r\n\n" % (lanes,))
        f.write("ALL = {\n")
        for model in lanes:
            if model not in all_splits:
                continue
            f.write("    %r: {\n" % model)
            for pair in sorted(all_splits[model], key=lambda p: (-p[0], -p[1])):
                f.write("        (%d, %d): %s,\n" % (pair[0], pair[1], all_splits[model][pair]))
            f.write("    },\n")
        f.write("}\n\nLANE_JOBS = [\n")
        for gpu, lane in enumerate(jobs):
            f.write("    %s,  # GPU %d\n" % ([(m, p) for m, p in lane], gpu))
        f.write("]\n")


def read_medians(runs, stages=("s1_stageA", "s1_stageB", "s1_repeat", "s1_final")):
    """{model: {pair: median latency s}} from the S1 exports -- used only to size the two runs."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for stage in stages:
        for f in glob.glob(os.path.join(os.path.expanduser(runs), stage, "runs", "*", "gpu*", "*",
                                        "mig_benchmark_results.csv")):
            model = os.path.basename(os.path.dirname(f)).split("_", 1)[1]
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    if r["status"] == "ok":
                        acc[model][(int(r["batch_size"]), int(r["microbatch_size"]))].append(
                            float(r["total_latency_ms"]) / 1000)
    if not acc:
        raise SystemExit(f"no S1 result CSVs under {runs}; pass --runs (the two runs are sized "
                         f"from S1's measured times)")
    return {m: {p: statistics.median(v) for p, v in d.items()} for m, d in acc.items()}


def build_run(fresh, stagec, lane_jobs, fresh_gpu, with_fresh):
    """(ALL, LANE_JOBS, report) for one run. with_fresh puts the fresh pairs on fresh_gpu."""
    jobs, all_splits, report = [], {}, []
    for gpu in range(len(lane_jobs)):
        if gpu == fresh_gpu and with_fresh:
            src, lane, name = fresh, list(fresh.LANE_JOBS[gpu]), "fresh pairs"
        else:
            src, lane, name = stagec, list(lane_jobs[gpu]), "stage C"
        for model, pair in lane:
            all_splits.setdefault(model, {})[pair] = list(src.ALL[model][pair])
        jobs.append(lane)
        report.append((gpu, name if lane else "idle", lane,
                       sum(len(src.ALL[m][p]) for m, p in lane)))
    return all_splits, jobs, report


def lane_names(jobs, fallback):
    """One LANES entry per lane. s_study.sh asserts all(ALL[k] for k in LANES), so an idle lane
    borrows a working lane's model name rather than one with no splits (that KeyError killed the
    stage on a dry run, 2026-12-14)."""
    busy = next((lane[0][0] for lane in jobs if lane), fallback)
    return [lane[0][0] if lane else busy for lane in jobs]


# --- run 1 / run 2 split ---------------------------------------------------
#
# run_parallel.sh waits for EVERY lane before the stage returns (run_parallel.sh:156), so a stage
# costs its slowest lane and a lane that finishes early just waits. Putting all of stage C in one
# stage beside the fresh pairs therefore does not overlap them usefully: GPU 2 finishes the fresh
# pairs in ~5.4 h and then idles ~8 h while GPU 0 works through 13.5 h, and only then can GPU 2
# start its own stage C. That schedule ran 2.9 h past the lease (review 2026-12-14).
#
# Two balanced runs instead. Run 1 is sized to the fresh pairs: every other lane takes as much of
# its own stage C as fits in that time, so all four lanes end together. Run 2 carries the rest,
# with the confirmation on FRESH_GPU ahead of its stage C -- the confirmation can only be built
# once run 1 is measured and exported, and that is exactly the run 1 / run 2 boundary.

def estimate_s(model, pair, medians):
    """A per-config run time for one pair. The fresh pairs are fresh -- no box has measured them --
    so for those the nearest measured pair of the same model is scaled by batch size (decode time
    is close to linear in batch at fixed microbatch). Sizing only: no ranking is read from this."""
    d = medians[model]
    if pair in d:
        return d[pair]
    b, mb = pair
    near = min(d, key=lambda q: (abs(q[1] - mb), abs(q[0] - b)))  # same microbatch size first
    return d[near] * b / near[0]


def pair_hours(module, model, pair, medians):
    """Estimated lane time for one pair: configs x (run time + per-config overhead)."""
    n = len(module.ALL[model][pair])
    return n * (estimate_s(model, pair, medians) + OVERHEAD_S[model]) / 3600.0


def split_runs(fresh, stagec, medians, fresh_gpu=FRESH_GPU):
    """({gpu: [(model, pair)]}, {gpu: [...]}) -- stage C divided into run 1 and run 2.

    Run 1's budget is the fresh-pair lane's own length, so no lane holds the others up. Pairs are
    taken longest-first, which packs the budget better and leaves the short tail for run 2."""
    budget = sum(pair_hours(fresh, m, p, medians) for m, p in fresh.LANE_JOBS[fresh_gpu])
    run1, run2 = {}, {}
    for gpu in range(len(stagec.LANE_JOBS)):
        if gpu == fresh_gpu:  # its run 1 is the fresh pairs; its stage C all falls to run 2
            run1[gpu], run2[gpu] = [], list(stagec.LANE_JOBS[gpu])
            continue
        order = sorted(stagec.LANE_JOBS[gpu], key=lambda mp: -pair_hours(stagec, mp[0], mp[1], medians))
        a, used = [], 0.0
        for model, pair in order:
            h = pair_hours(stagec, model, pair, medians)
            if used + h <= budget:
                a.append((model, pair))
                used += h
        # keep each run in the source module's own order, so --stop-at still cuts the cheap tail
        run1[gpu] = [mp for mp in stagec.LANE_JOBS[gpu] if mp in a]
        run2[gpu] = [mp for mp in stagec.LANE_JOBS[gpu] if mp not in a]
    return run1, run2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", default="s2_freshpair_split_order")
    ap.add_argument("--stagec", default="s1_stageC_split_order")
    ap.add_argument("--runs", default="~/Desktop/AP/logs", help="S1 export root, to size the runs")
    ap.add_argument("--out1", default=os.path.join(HERE, "s2_run1_split_order.py"))
    ap.add_argument("--out2", default=os.path.join(HERE, "s2_run2_split_order.py"))
    ap.add_argument("--confirm", help="the confirmation module (s2_confirm_split_order), built "
                                      "from run 1's results; run 2 carries its jobs on GPU 2")
    ap.add_argument("--check", action="store_true",
                    help="only report whether the modules on disk are still current; write nothing")
    a = ap.parse_args()

    fresh = importlib.import_module(a.fresh)
    stagec = importlib.import_module(a.stagec)

    if a.check:
        # The gate the launcher runs on the box, before either run. It asks one question -- do the
        # modules on disk still hold the splits their source modules give? -- and must not need the
        # S1 exports to answer it: how the work was divided between the two runs is a Mac decision,
        # already baked into the modules, and recomputing it on the box would need the S1 logs
        # shipped there for nothing (review 2026-12-14). So the division is read back from the
        # modules themselves and only the split lists are checked against the sources.
        conf = None
        if a.confirm:
            conf = importlib.import_module(a.confirm)
        elif os.path.exists(os.path.join(HERE, "s2_confirm_split_order.py")):
            conf = importlib.import_module("s2_confirm_split_order")
        problems = check_against_sources(a.out1, a.out2, fresh, stagec, conf)
        if problems:
            raise SystemExit("STALE: the run modules are not what "
                             f"{a.fresh} and {a.stagec} now say they should be:\n  "
                             + "\n  ".join(problems)
                             + "\n\nrebuild them (python3 s2_combined_lists.py) before launching, or "
                               "the stage measures a list the source modules no longer say it should")
        print(f"{os.path.basename(a.out1)} and {os.path.basename(a.out2)} are current "
              f"with {a.fresh} and {a.stagec}")
        return

    medians = read_medians(a.runs)
    run1_jobs, run2_jobs = split_runs(fresh, stagec, medians)
    s1 = build_run(fresh, stagec, run1_jobs, FRESH_GPU, with_fresh=True)
    s2 = build_run(fresh, stagec, run2_jobs, FRESH_GPU, with_fresh=False)

    # Run 2 carries the confirmation. It can only be built once run 1 is measured and exported, so
    # before that this is a two-step build: run 2 without it now (to see the plan), and again with
    # --confirm at the run 1 / run 2 boundary. Building run 2 without it and launching anyway is
    # exactly the hole the 2026-12-14 review found, so say so loudly.
    n_conf = 0
    if a.confirm:
        n_conf = add_confirmation(s2[0], s2[1], s2[2], importlib.import_module(a.confirm))

    for n, (path, (all_splits, jobs, report)) in enumerate(((a.out1, s1), (a.out2, s2)), 1):
        print(f"run {n}:")
        total = 0
        for gpu, name, lane, cfgs in report:
            total += cfgs
            # size from the lists actually built, not from a source module: the confirmation's
            # pairs are in neither source (KeyError when they were looked up there)
            h = sum(len(all_splits[m][p]) * (estimate_s(m, p, medians) + OVERHEAD_S[m]) / 3600.0
                    for m, p in lane)
            print(f"  GPU {gpu}: {name:22} {len(lane):2d} pairs, {cfgs:4d} configs, {h:5.2f} h")
        write_module(all_splits, jobs, lane_names(jobs, stagec.LANES[0]), path, report)
        print(f"  {total} configs -> {path}\n")

    if a.confirm:
        print(f"run 2 carries the confirmation: {n_conf} configs, first in GPU {FRESH_GPU}'s lane\n")
        print("order on the box:\n"
              "  ./s_study.sh run2          GPU 2 confirmation + its stage C, the others the rest")
    else:
        print("WARNING: run 2 has NO confirmation jobs yet -- it budgets the time but measures\n"
              "nothing, so the fresh-pair regrets would rest on one run each. After run 1:\n"
              "  python3 s2_confirm_lists.py --runs <export> --picks picks.json\n"
              "  python3 s2_combined_lists.py --confirm s2_confirm_split_order\n")
        print("order on the box:\n"
              "  ./s_study.sh run1          GPU 2 fresh pairs, the others their stage C share\n"
              "  (export, build the confirmation list, rebuild run 2 with --confirm)\n"
              "  ./s_study.sh run2          GPU 2 confirmation + its stage C, the others the rest")


if __name__ == "__main__":
    main()
