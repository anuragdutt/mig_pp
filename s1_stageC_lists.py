"""S1 stage C list builder: a second run of every split S1 scored, so regret rests on two
measurements instead of one. Writes s1_stageC_split_order.py in the repo root.

Per model and pair, the list is:
  - every split within 3% of that pair's best measured median (the "3% group": the splits whose
    ranking the second run can actually change)
  - the frozen v1 pick and the GPipe v1 pick, inside the 3% group or not -- the picks carry the
    acceptance criteria, so they are measured again whatever their regret was
  - the baselines S1 measured (memory-proportional, GPC-proportional, even) where they were run

This is the second run the S1 score's noise caveat asks for (SCORING.md: "S2's stage C gives the
second runs"). It reads S1's measured medians ONLY to decide which splits to re-run -- no ranking,
no constant, and no model change is derived from them.

    python3 s1_stageC_lists.py                 # from the default S1 export root
    python3 s1_stageC_lists.py --runs <dir>    # another export root

Lane assignment keeps each model on its S1 home GPU (0 vicuna, 1 llama, 2 qwen, 3 mistral), pairs
ordered cheapest-first from their own measured wall time, so `--stop-at` loses the least.
"""
import argparse
import collections
import csv
import glob
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import s1_lists

RUNS = os.path.expanduser("~/Desktop/AP/logs")
STAGES = ("s1_stageA", "s1_stageB", "s1_repeat", "s1_final")  # every S1 measurement that counts
HOME_GPU = {"vicuna_13b": 0, "llama_13b": 1, "qwen_14b": 2, "mistral_24b": 3}
LANES = ["vicuna_13b", "llama_13b", "qwen_14b", "mistral_24b"]
GROUP = 1.03  # "3% group": within 3% of the pair's best measured median
# The baselines S1 measured, reported alongside the picks (s1_lists.py): even, memory-proportional
# 4:2:1:1 scaled to the model, GPC-proportional. Matched by value, so a model whose layer count makes
# two of them identical contributes one split.
# Taken from s1_lists.baselines so the two can never drift: hardcoding them once already put the
# 48-layer GPC baseline at [21, 13, 7, 7] when S1 measured [20, 14, 7, 7] (review 2026-12-14).
BASELINES = {tuple(b) for L in (40, 48) for b in s1_lists.baselines(L)}


def read_s1(runs):
    """({model: {pair: {split: [latency s, ...]}}}, {model: {pair: gpu}}, files read).

    The per-pair GPU is the one S1 measured it on: stage C re-runs on the same GPU, so the second
    measurement is comparable with the first (review 2026-12-14; three pairs had been rebalanced)."""
    out = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    where = collections.defaultdict(dict)
    files = 0
    for stage in STAGES:
        for f in glob.glob(os.path.join(runs, stage, "runs", "*", "gpu*", "*", "mig_benchmark_results.csv")):
            model = os.path.basename(os.path.dirname(f)).split("_", 1)[1]
            gpu = int(os.path.basename(os.path.dirname(os.path.dirname(f)))[3:])
            files += 1
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    if r["status"] != "ok":
                        continue
                    pair = (int(r["batch_size"]), int(r["microbatch_size"]))
                    out[model][pair][r["split"]].append(float(r["total_latency_ms"]) / 1000)
                    where[model].setdefault(pair, gpu)  # first stage that measured it owns the pair
    if not files:
        raise SystemExit(f"no S1 result CSVs under {runs}; pass --runs")
    return out, where, files


def parse_split(s):
    return [int(x) for x in s.strip("[]() ").replace(",", " ").split()]


def lists_for(data, picks):
    """{model: {pair: [split, ...]}} + a per-pair report of what went in and why."""
    out, report = {}, []
    for model in LANES:
        if model not in data:
            continue
        out[model] = {}
        for pair, splits in data[model].items():
            med = {s: statistics.median(v) for s, v in splits.items()}
            best = min(med.values())
            chosen, why = [], {}

            def add(s, tag):
                if s is None or s in why:
                    return
                why[s] = tag
                chosen.append(s)

            for s, v in sorted(med.items(), key=lambda kv: kv[1]):
                if v <= best * GROUP:
                    add(s, "3% group")
            # the baselines S1 measured: they are reported next to the picks, so they need the same
            # two measurements even when they are nowhere near the 3% group (review 2026-12-14)
            for s in med:
                if tuple(parse_split(s)) in BASELINES:
                    add(s, "baseline")
            for tag, table in (("v1 pick", picks.get("GRAPH", {})), ("gpipe pick", picks.get("GPIPE", {}))):
                p = table.get(model, {}).get(pair)
                if p is not None:
                    key = next((s for s in med if parse_split(s) == list(p)), None)
                    add(key, tag)  # only if S1 measured it: an unmeasured pick has no second run to give
            # a split S1 already measured twice (the 11/30 repeat stage) does not need a third:
            # stage C exists to get every scored split to two measurements, not beyond
            keep = [s for s in chosen if len(splits[s]) < 2]
            thirds = len(chosen) - len(keep)
            out[model][pair] = [parse_split(s) for s in keep]
            report.append((model, pair, [(s, why[s]) for s in keep], med, best, thirds))
    return out, report


def lane_jobs(lists, data, where):
    """Each pair back on the GPU S1 measured it on; within a lane, cheapest pair first."""
    jobs = [[] for _ in range(4)]
    for model, pairs in lists.items():
        cost = {}
        for pair, splits in pairs.items():
            med = [statistics.median(v) for v in data[model][pair].values()]
            cost[pair] = statistics.median(med) * len(splits)
        for pair in sorted(pairs, key=lambda p: cost[p]):
            jobs[where[model].get(pair, HOME_GPU[model])].append((model, pair))
    return jobs


def write_module(lists, jobs, path, files):
    with open(path, "w") as f:
        f.write('"""S1 stage C splits, written by s1_stageC_lists.py (%d S1 result files read).\n\n'
                "A second measurement of every split S1 scored: per pair the 3%% group (within 3%% of the\n"
                "best measured median) plus the frozen v1 and GPipe picks wherever S1 measured them.\n"
                "Each model on its S1 home GPU, cheapest pair first so --stop-at loses the least.\n"
                'S1 medians are read only to choose the splits -- no ranking or constant comes from them."""\n\n'
                % files)
        f.write("LANES = %r\n\n" % (LANES,))
        f.write("ALL = {\n")
        for model in LANES:
            if model not in lists:
                continue
            f.write("    %r: {\n" % model)
            for pair in sorted(lists[model], key=lambda p: (-p[0], -p[1])):
                f.write("        (%d, %d): %s,\n" % (pair[0], pair[1], lists[model][pair]))
            f.write("    },\n")
        f.write("}\n\nLANE_JOBS = [\n")
        for gpu, lane in enumerate(jobs):
            f.write("    %s,  # GPU %d\n" % ([(m, p) for m, p in lane], gpu))
        f.write("]\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=RUNS, help="S1 export root (default %(default)s)")
    ap.add_argument("--out", default=os.path.join(HERE, "s1_stageC_split_order.py"))
    a = ap.parse_args()

    data, where, files = read_s1(a.runs)
    try:
        import s1_picks
        picks = {"GRAPH": s1_picks.GRAPH, "GPIPE": s1_picks.GPIPE}
    except ImportError:
        print("WARNING: s1_picks.py not importable; the picks are not forced into the list\n")
        picks = {}

    lists, report = lists_for(data, picks)
    jobs = lane_jobs(lists, data, where)

    total = 0
    for model, pair, chosen, med, best, thirds in sorted(report):
        tags = collections.Counter(t for _, t in chosen)
        total += len(chosen)
        print(f"{model:13} {str(pair):>9}: {len(chosen):3d} splits  "
              + ", ".join(f"{k} {v}" for k, v in tags.items())
              + f"   (of {len(med)} measured, best {best:.1f} s"
              + (f"; {thirds} already measured twice, skipped)" if thirds else ")"))
    print(f"\n{total} configs")
    for gpu, lane in enumerate(jobs):
        n = sum(len(lists[m][p]) for m, p in lane)
        print(f"  GPU {gpu}: {len(lane)} pairs, {n} configs")
    write_module(lists, jobs, a.out, files)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
