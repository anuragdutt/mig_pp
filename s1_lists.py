"""
S1 (4 x A100-SXM4-80GB, MIG 40/20/10/10, main condition): the stage-A split lists for the four big
models, by the rule agreed with the user on 2026-11-28 (new-plan.md, "S runs"). Torch-free.

Centre per microbatch count: Mistral-7B's best split on the 40GB card under the main condition
(P3 Run B steps 1-2; used here only to place the search, never for the ILP), scaled to the model's
layer count. 32 microbatches reuse 16's centre (the 40GB card has no 32-microbatch pair). Around it:
  2 microbatches   along the ridge (more on rank 0 = less on rank 1): rank 0 = centre +- w in steps
                   of 2, rank 2 = centre +- 1, rank 3 = centre, rank 1 = the rest
  4+ microbatches  rank 0 = centre +- w, rank 1 = centre +- 1 (1-layer steps), rank 3 = centre,
                   rank 2 = the rest
w (WIDTH) is the same for every model (user, 2026-11-28: every model gets the same lists). Every
split has >= 1 decoder layer on every rank (SCORING.md, "Search space") and fits in memory at its
pair (memory_limits). oracle_v2 seeds nothing.

Lanes: GPU i runs its home model's pairs (LANES[i]), then, so that every lane takes about as long,
whole pairs of the heavier models moved off their home lane (balance()); a pair's splits all run on
one card. The estimate uses oracle_v2's job wall times (its raw sweep logs, on the Mac).

Writes s1_stageA_split_order.py (LANES = home model per GPU, ALL = {model: {pair: [splits]}},
LANE_JOBS = [[(model, pair), ...] per GPU, in run order]) and prints per lane its jobs and hours.
Never prints a latency.

Edit CONFIG in main(), then:  .venv/bin/python s1_lists.py
"""

import csv
import glob
import json
import os
import statistics
import zoneinfo
from datetime import datetime, timedelta

import memory_limits

SLICE_GB = [40, 20, 10, 10]
LANES = ["vicuna_13b", "llama_13b", "qwen_14b", "mistral_24b"]  # GPU 0, 1, 2, 3

# Pairs by microbatch count, in run order (2-4 microbatch pairs first).
GROUPS = {2: [(8, 4), (16, 8), (32, 16), (64, 32)], 4: [(8, 2), (16, 4), (32, 8), (64, 16)],
          8: [(16, 2), (32, 4), (64, 8)], 16: [(32, 2), (64, 4)], 32: [(64, 2)]}

# Mistral-7B, 40GB card, main condition, best split per microbatch count (Run B steps 1-2:
# (8,4) and (16,8) [23, 6, 2, 1], (32,16) [22, 7, 2, 1]; 4: all three [20, 9, 2, 1]; 8: both
# [17, 9, 4, 2]; 16: [16, 9, 4, 3]). Search placement only.
PCIE_BEST = {2: (23, 6, 2, 1), 4: (20, 9, 2, 1), 8: (17, 9, 4, 2), 16: (16, 9, 4, 3)}

# Rank-0 half-width per microbatch count, the same for every model (user, 2026-11-28).
WIDTH = {2: 4, 4: 2, 8: 2, 16: 2, 32: 2}

# oracle_v2's raw sweep logs (2026-10-01/02, updated harness): job wall times for the hours
# estimate only. Not the repo's oracle/ directory (old harness, never read).
ORACLE_V2_LOGS = "~/Desktop/AP/logs/oracle/intra_gpu/80gb/40_20_10_10"


def scale(split, layers):
    """A split scaled to `layers` layers: largest remainder, ties to the lower rank."""
    raw = [x * layers / sum(split) for x in split]
    out = [int(x) for x in raw]
    order = sorted(range(len(raw)), key=lambda i: (raw[i] - int(raw[i]), -i), reverse=True)
    for i in order[: layers - sum(out)]:
        out[i] += 1
    return out


def centre(n_microbatches, layers):
    return scale(PCIE_BEST[min(n_microbatches, 16)], layers)


def candidates(n_microbatches, layers, width):
    """Stage-A candidates around the centre for one microbatch count (before the memory check)."""
    c = centre(n_microbatches, layers)
    out = []
    if n_microbatches == 2:
        for r0 in range(c[0] - width, c[0] + width + 1, 2):
            for r2 in range(c[2] - 1, c[2] + 2):
                out.append((r0, layers - r0 - r2 - c[3], r2, c[3]))
    else:
        for r0 in range(c[0] - width, c[0] + width + 1):
            for r1 in range(c[1] - 1, c[1] + 2):
                out.append((r0, r1, layers - r0 - r1 - c[3], c[3]))
    return [s for s in out if min(s[:3]) >= 1]


def stage_a(model):
    """{pair: [splits]} for one model, pairs in GROUPS order, memory-checked."""
    shape = memory_limits.REFERENCE_SHAPES[model]
    mm = memory_limits.MemoryModel(shape)
    lists = {}
    for n, pairs in GROUPS.items():
        cands = candidates(n, shape["L"], WIDTH[n])
        for pair in pairs:
            lists[pair] = [list(s) for s in cands if not mm.oom_ranks(list(s), *pair, SLICE_GB)]
    return lists


def seconds_per_config(model, log_dir):
    """{pair: est. seconds per config}: oracle_v2's median latency at the pair + the model's mean
    per-config overhead (job wall time minus summed latencies). None without the logs."""
    lat, over = {}, []
    for d in glob.glob(os.path.join(os.path.expanduser(log_dir), "*", "*", "gpu*", f"*_{model}")):
        with open(os.path.join(d, "mig_benchmark_results.csv")) as f:
            rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
        with open(os.path.join(d, "benchmark.log")) as f:
            log = f.read().splitlines()
        if not rows or not log:
            continue
        t0, t1 = (datetime.strptime(x[:19], "%Y-%m-%d %H:%M:%S") for x in (log[0], log[-1]))
        over.append(((t1 - t0).total_seconds() - sum(float(r["total_latency_ms"]) / 1000 for r in rows)) / len(rows))
        for r in rows:
            lat.setdefault((int(r["batch_size"]), int(r["microbatch_size"])), []).append(float(r["total_latency_ms"]) / 1000)
    if not over:
        return None
    o = statistics.mean(over)
    return {p: statistics.median(v) + o for p, v in lat.items()}


def balance(lists, hours):
    """[[(model, pair), ...] per GPU]: each GPU's home pairs, then pairs moved from the lane with the
    most work to the one with the least while that lowers the longest lane. Only pairs of the models
    whose home lane starts above the mean move, the last in run order first (deterministic). hours: {(model, pair): estimated h}."""
    lanes = [[(m, p) for p in lists[m]] for m in LANES]
    load = [sum(hours[j] for j in lane) for lane in lanes]
    movable = {LANES[i] for i in range(len(LANES)) if load[i] > sum(load) / len(load)}  # the heavier models
    while True:
        h, l = load.index(max(load)), load.index(min(load))
        if LANES[h] not in movable:
            return lanes
        best = None
        for j in reversed([j for j in lanes[h] if j[0] == LANES[h]]):
            new = max(load[h] - hours[j], load[l] + hours[j])
            if new < load[h] - 1e-9 and (best is None or new < best[0] - 1e-9):
                best = (new, j)
        if best is None:
            return lanes
        j = best[1]
        lanes[h].remove(j)
        lanes[l].append(j)
        load[h] -= hours[j]
        load[l] += hours[j]


def write_module(path, lists, lane_jobs):
    with open(path, "w") as f:
        f.write('"""S1 stage-A split lists, written by s1_lists.py (rule: new-plan.md, "S runs").\n'
                'LANES: model per GPU (0-3). ALL: {model: {(batch, microbatch): [splits]}}."""\n\n')
        f.write(f"LANES = {LANES!r}\n\nALL = {{\n")
        for model in LANES:
            f.write(f"    {model!r}: {{\n")
            for pair, splits in lists[model].items():
                f.write(f"        {pair}: {splits},\n")
            f.write("    },\n")
        f.write("}\n\nLANE_JOBS = [\n")
        for gpu, jobs in enumerate(lane_jobs):
            f.write(f"    {jobs!r},  # GPU {gpu}\n")
        f.write("]\n")


# --- stage B (built at the Sunday handoff, after the freeze) ------------------------------------

def baselines(layers):
    """even, GPC 3:2:1:1, memory 4:2:1:1 (frozen for Run B; the same rule here)."""
    return [scale(w, layers) for w in ((1, 1, 1, 1), (3, 2, 1, 1), (4, 2, 1, 1))]


def one_layer_moves(split):
    out = []
    for i in range(4):
        for j in range(4):
            if i != j and split[i] > 0:
                s = list(split)
                s[i] -= 1
                s[j] += 1
                out.append(tuple(s))
    return out


def resolve_run(pattern):
    """The one run directory a path or glob names (an export holds runs/<id>/)."""
    hits = sorted(glob.glob(os.path.expanduser(pattern)))
    if len(hits) != 1:
        raise SystemExit(f"NO LIST WRITTEN: {pattern} names {len(hits)} run directories, want 1: {hits}")
    return hits[0]


def read_run(run_dir):
    """{(model, pair): {"splits": {split: [ms]}, "sec": wall s per config}} from a run directory's
    job dirs (job.json, mig_benchmark_results.csv, started_at / finished_at). A CSV row whose batch /
    microbatch is not its job's pair stops the read (several pairs share a split list)."""
    out = {}
    for jpath in sorted(glob.glob(os.path.join(os.path.expanduser(run_dir), "gpu*", "*", "job.json"))):
        d = os.path.dirname(jpath)
        with open(jpath) as f:
            job = json.load(f)
        key = (job["model_key"], tuple(job["batch_mb_pairs"][0]))
        rows = []
        if os.path.exists(os.path.join(d, "mig_benchmark_results.csv")):
            with open(os.path.join(d, "mig_benchmark_results.csv")) as f:
                rows = list(csv.DictReader(f))
        e = out.setdefault(key, {"splits": {}, "sec": None})
        bad = [r for r in rows if (int(r["batch_size"]), int(r["microbatch_size"])) != key[1]]
        if bad:
            raise SystemExit(f"NO LIST WRITTEN: {d}: {len(bad)} rows are not its job's pair {key[1]}")
        for r in rows:
            if r["status"] == "ok":
                e["splits"].setdefault(tuple(json.loads(r["split"])), []).append(float(r["total_latency_ms"]))
        try:
            with open(os.path.join(d, "started_at")) as f0, open(os.path.join(d, "finished_at")) as f1:
                wall = int(f1.read()) - int(f0.read())
            if rows:
                e["sec"] = wall / len(rows)
        except (OSError, ValueError):
            pass
    return out


def refinement(model, pair, measured, group_pct):
    """Stage-B candidates for one pair, best first: one-layer moves and the rank 2 <-> 3 swap of
    every split within group_pct of the pair's best, not measured, >= 1 layer on every rank
    (SCORING.md, "Search space"), fitting in memory; sorted by (fastest parent, split)."""
    shape = memory_limits.REFERENCE_SHAPES[model]
    mm = memory_limits.MemoryModel(shape)
    med = {s: statistics.median(v) for s, v in measured.items()}
    best = min(med.values())
    parents = {}
    for p in (s for s, v in med.items() if v <= best * (1 + group_pct / 100)):
        for c in one_layer_moves(p) + [(p[0], p[1], p[3], p[2])]:
            parents[c] = min(parents.get(c, float("inf")), med[p])
    ok = [(v, c) for c, v in parents.items() if c not in med and min(c) >= 1
          and not mm.oom_ranks(list(c), *pair, SLICE_GB)]
    return [list(c) for _, c in sorted(ok)]


def stage_b(a_data, picks, lane_jobs_a, hours_free, margin, group_pct):
    """-> (fixed, refine, cap, lane_hours). fixed[model][pair] = picks + baselines not yet measured;
    refine[model][pair] = the first `cap` candidates; cap = the largest number, the same for every
    pair, that keeps every lane (pairs stay on their stage-A card) within hours_free."""
    fixed, cands, sec = {}, {}, {}
    for (model, pair), e in a_data.items():
        shape = memory_limits.REFERENCE_SHAPES[model]
        mm = memory_limits.MemoryModel(shape)
        want = [t[model][pair] for t in picks.values()] + baselines(shape["L"])  # every frozen version's picks
        f = []
        for s in want:
            s = list(s)
            if tuple(s) not in e["splits"] and s not in f and not mm.oom_ranks(s, *pair, SLICE_GB):
                f.append(s)
        fixed.setdefault(model, {})[pair] = f
        # a split already on the fixed list is never measured twice: its slot goes to a new split
        cands.setdefault(model, {})[pair] = [c for c in refinement(model, pair, e["splits"], group_pct) if c not in f]
        sec[(model, pair)] = e["sec"]

    def lane_hours(cap):
        return [margin * sum((len(fixed[m][tuple(p)]) + min(cap, len(cands[m][tuple(p)]))) * sec[(m, tuple(p))]
                             for m, p in lane) / 3600 for lane in lane_jobs_a]

    need = lane_hours(0)
    short = [f"GPU {g}: picks + baselines need ~{h:.1f} h, {hours_free:.1f} h left" for g, h in enumerate(need)
             if h > hours_free]
    if short:  # a deadline stop would cut a frozen pick or a baseline: no plan
        raise SystemExit("NO LIST WRITTEN, the fixed jobs alone do not fit:\n  " + "\n  ".join(short))
    cap = 0
    top = max(len(v) for m in cands.values() for v in m.values())
    while cap < top and max(lane_hours(cap + 1)) <= hours_free:
        cap += 1
    refine = {m: {p: v[:cap] for p, v in mp.items()} for m, mp in cands.items()}
    return fixed, refine, cap, lane_hours(cap)


def write_module_b(path, lane_jobs_a, fixed, refine, cap, header):
    """LANE_JOBS: per GPU, the fixed jobs of its pairs first, then the refinement jobs (a deadline
    stop cuts refinement, not the picks and baselines). ALL = fixed + refine per pair."""
    with open(path, "w") as f:
        f.write(f'"""{header}"""\n\nLANES = {LANES!r}\nCAP = {cap}\n\nPARTS = {{\n')
        for part, d in (("fixed", fixed), ("refine", refine)):
            f.write(f"    {part!r}: {{\n")
            for model in LANES:
                f.write(f"        {model!r}: {{\n")
                for pair, splits in d[model].items():
                    f.write(f"            {pair}: {splits},\n")
                f.write("        },\n")
            f.write("    },\n")
        f.write("}\n\nALL = {m: {p: PARTS['fixed'][m][p] + PARTS['refine'][m][p] for p in PARTS['fixed'][m]} "
                "for m in LANES}\n\nLANE_JOBS = [\n")
        for gpu, lane in enumerate(lane_jobs_a):
            jobs = [(m, tuple(p), part) for part, d in (("fixed", fixed), ("refine", refine))
                    for m, p in lane if d[m][tuple(p)]]
            f.write(f"    {jobs!r},  # GPU {gpu}\n")
        f.write("]\n")


def main_b(config):
    """Stage B at the handoff. Needs the frozen picks (s1_picks.py: GRAPH, GPIPE = {model: {pair:
    split}}): no list is built from stage A's data before the freeze."""
    import importlib
    c = config
    try:
        picks = importlib.import_module(c["picks_module"])
    except ImportError:
        raise SystemExit(f"NO LIST WRITTEN: {c['picks_module']} is missing (freeze the picks first)")
    # the primary's tables are required, before any stage-A result is read; the v1 / v2 tables are optional
    # (an inconclusive probe v7.2 freezes v1 only), but a version comes with both its tables or neither
    missing = [n for n in ("GRAPH", "GPIPE") if not getattr(picks, n, None)]
    missing += [f"{a} without {b}" for a, b in (("GRAPH_V1", "GPIPE_V1"), ("GPIPE_V1", "GRAPH_V1"),
                                                ("GRAPH_V2", "GPIPE_V2"), ("GPIPE_V2", "GRAPH_V2"))
                if hasattr(picks, a) and not hasattr(picks, b)]
    if missing:
        raise SystemExit(f"NO LIST WRITTEN: {c['picks_module']} lacks {', '.join(missing)} (freeze the picks first)")
    stage_a_mod = importlib.import_module(c["stage_a_module"])
    a_data = read_run(resolve_run(c["stage_a_run"]))
    want = {(m, tuple(p)) for lane in stage_a_mod.LANE_JOBS for m, p in lane}
    problems = [f"{m} {p}: no ok rows in stage A" for m, p in sorted(want) if not a_data.get((m, p), {}).get("splits")]
    problems += [f"{m} {p}: no wall time in stage A" for m, p in sorted(want) if not a_data.get((m, p), {}).get("sec")]
    # every frozen version's picks (GRAPH / GPIPE = the primary; *_V1 / *_V2 when the freeze wrote both),
    # so the version that is not primary is measured too
    tables = {n: getattr(picks, n) for n in ("GRAPH", "GPIPE", "GRAPH_V1", "GPIPE_V1", "GRAPH_V2", "GPIPE_V2")
              if hasattr(picks, n)}
    problems += [f"{m} {p}: no frozen pick in {n}" for m, p in sorted(want) for n, t in tables.items()
                 if p not in t.get(m, {})]
    for m, p in sorted(want):  # a pick outside the search space never reaches the GPU
        layers = memory_limits.REFERENCE_SHAPES[m]["L"]
        for name, table in tables.items():
            s = table.get(m, {}).get(p)
            if s is not None and (len(s) != 4 or sum(s) != layers or min(s) < 1):
                problems.append(f"{m} {p}: {name} pick {list(s)} breaks the search space "
                                f"(4 ranks, {layers} layers, >= 1 on every rank; SCORING.md)")
    if problems:
        raise SystemExit("NO LIST WRITTEN:\n  " + "\n  ".join(problems))
    tz = zoneinfo.ZoneInfo("America/New_York")
    deadline = datetime.strptime(c["deadline"], "%Y-%m-%d %H:%M").replace(tzinfo=tz)
    start = (datetime.strptime(c["b_start"], "%Y-%m-%d %H:%M").replace(tzinfo=tz) if c["b_start"]
             else datetime.now(tz) + timedelta(minutes=c["start_in_min"]))
    hours_free = (deadline - start).total_seconds() / 3600
    if hours_free <= 0:
        raise SystemExit(f"NO LIST WRITTEN: start {start:%a %m/%d %H:%M} is after the deadline")
    fixed, refine, cap, lane_h = stage_b({k: a_data[k] for k in want}, tables,
                                         stage_a_mod.LANE_JOBS, hours_free, c["margin_b"], c["group_pct"])
    print(f"stage B: start {start:%a %m/%d %I:%M %p} EST, stop {deadline:%a %m/%d %I:%M %p} EST -> {hours_free:.1f} h "
          f"per lane; cap {cap} refinement splits per pair (the same for every pair)")
    for gpu, lane in enumerate(stage_a_mod.LANE_JOBS):
        nf = sum(len(fixed[m][tuple(p)]) for m, p in lane)
        nr = sum(len(refine[m][tuple(p)]) for m, p in lane)
        print(f"  GPU {gpu}: {nf} picks/baselines + {nr} refinement splits, ~{lane_h[gpu]:.1f} h (x{c['margin_b']})")
    path = os.path.join(c["out_dir"], "s1_stageB_split_order.py")
    write_module_b(path, stage_a_mod.LANE_JOBS, fixed, refine, cap,
                   f"S1 stage-B split lists, written by s1_lists.py (cap {cap}, start {start:%m/%d %H:%M} EST).")
    print(f"wrote {path}")


def main(config=None):
    CONFIG = config or dict(
        stage="A",  # "A": stage-A lists; "B": stage-B lists at the handoff (after the freeze)
        out_dir=os.path.dirname(os.path.abspath(__file__)),
        oracle_v2_logs=ORACLE_V2_LOGS,  # hours estimate only; skipped where the logs are absent
        margin=1.1,  # stage A: x oracle_v2's job times (Mistral-7B ran ~9% over its estimate in Run B)
        margin_b=1.05,  # stage B: x stage A's own job times; --stop-at is the hard stop
        # stage B only:
        stage_a_run="~/Desktop/AP/logs/s1_stageA/runs/2*",  # stage A's run directory in its export (one)
        stage_a_module="s1_stageA_split_order",
        picks_module="s1_picks",  # frozen GRAPH / GPIPE picks
        deadline="2026-11-30 14:00",  # US Eastern: s_study.sh --stop-at; leaves 30 min to export
        b_start="",  # US Eastern 'YYYY-MM-DD HH:MM'; "" = now + start_in_min
        start_in_min=20,  # commit, push, pull, dry run
        group_pct=3.0,
    )
    c = CONFIG
    if c["stage"] == "B":
        return main_b(c)
    lists = {model: stage_a(model) for model in LANES}
    sec = {model: seconds_per_config(model, c["oracle_v2_logs"]) for model in LANES}
    if not all(sec.values()):
        raise SystemExit(f"no oracle_v2 job times under {c['oracle_v2_logs']}: the lanes cannot be balanced")
    hours = {(m, p): c["margin"] * len(v) * sec[m][p] / 3600 for m in LANES for p, v in lists[m].items()}
    for model in LANES:
        layers = memory_limits.REFERENCE_SHAPES[model]["L"]
        print(f"{model} ({layers} layers): {sum(len(v) for v in lists[model].values())} splits, "
              f"~{sum(h for (m, _), h in hours.items() if m == model):.1f} h on one lane")
        for n_mb, pairs in GROUPS.items():
            print(f"  {n_mb:2} microbatches, centre {centre(n_mb, layers)}: "
                  + ", ".join(f"{p} {len(lists[model][p])}" for p in pairs))
    lane_jobs = balance(lists, hours)
    print(f"\nlanes (x{c['margin']} margin):")
    for gpu, jobs in enumerate(lane_jobs):
        guests = [f"{m} {p}" for m, p in jobs if m != LANES[gpu]]
        print(f"  GPU {gpu} {LANES[gpu]}: {len(jobs)} jobs, {sum(len(lists[m][p]) for m, p in jobs)} splits, "
              f"~{sum(hours[j] for j in jobs):.1f} h; then {guests or 'nothing else'}")
    path = os.path.join(c["out_dir"], "s1_stageA_split_order.py")
    write_module(path, lists, lane_jobs)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
