"""
S1 freeze, at the Sunday handoff, before any stage-A data is opened: the graph ILP's and the GPipe
ILP's picks for the 4 S models x 14 pairs, each pair on the probe set of the GPU its stage-A job ran
on (s1_stageA_split_order.LANE_JOBS). Writes s1_picks.py (GRAPH, GPIPE = the primary version, read by
s1_lists.py stage B; GRAPH_V1 / GPIPE_V1 / GRAPH_V2 / GPIPE_V2 for the record) and the probe sets as
mig_pp/milp/probe_sets/mig-s-1-gpu<N>.json. Never reads a benchmark result.

  v1  the frozen setup (SCORING.md): clock="fast", live kernel-boundary gap, no pool term, samples 8,
      at least 1 layer on every rank, exact search
  v2  v1 + launch measured with a deep GPU queue (probe v7.2: launch_us x the median deep_real /
      shallow ratio; only if the queue stayed deep in >= 90% of stacks) + the clock mode with mig-s-1's
      governor-response probe (clock="schedutil"). GPIPE_V2 takes the launch change only: the GPipe ILP
      has no clock mode (it never applies the governor slowdown).

PRIMARY is set in CONFIG after the v2 validation on earlier data (wip/ilp_v2_validate.py), before
stage A's data is opened. Needs PuLP < 3 (as the ILP tests).

Edit CONFIG in main(), then:  PYTHONPATH=<pulplib> .venv/bin/python s1_freeze.py
"""

import importlib
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "mig_pp", "milp"), HERE]
import gpipe_placement as gp  # noqa: E402
import graph_placement as g  # noqa: E402
import memory_limits  # noqa: E402
import probe_constants  # noqa: E402

SLICE_GB = [40, 20, 10, 10]


DEEP_OK_MIN = 0.9  # pre-registered: below this share of deep stacks the probe is inconclusive


def launch_ratio(path, method="deep_real"):
    """(median over models and contexts of probe v7.2's method / shallow per-layer launch time, the lowest
    share of that method's stacks whose queue stayed deep). Below DEEP_OK_MIN the probe did not measure a
    deep queue: inconclusive, and v2 is neither built nor promoted."""
    with open(os.path.expanduser(path)) as f:
        res = json.load(f)["results"]
    ratio = statistics.median(r["methods"][method]["us_per_layer"] / r["methods"]["shallow"]["us_per_layer"]
                              for r in res.values())
    ok = [r["methods"][method].get("deep_ok") for r in res.values()]
    return ratio, (min(ok) if all(o is not None for o in ok) else None)


def clock_model(path):
    """(slow factor, {step period ms: busy threshold}) from probe_cpu_interactions.json (part B)."""
    with open(os.path.expanduser(path)) as f:
        return probe_constants.clock_from_probe(json.load(f))


def config_for(consts, model, version, ratio=None, clock=None):
    c = {k: v for k, v in consts.items() if not k.startswith(("recv_copy_pool", "pool_"))}  # 1 thread: no pool
    c["gap_mode"] = "live"
    cfg = dict(model=model, slice_gb=SLICE_GB, card="A100-80GB", seq_len=64, max_new_tokens=512, samples=8,
               min_last_rank_layers=1, clock="fast", constants=c)
    if version == "v2":
        c["launch_us"] = consts["launch_us"] * ratio
        c["clock_slow_factor"], c["clock_threshold_by_period"] = clock
        cfg["clock"] = "schedutil"
    return cfg


def picks(sets, lane_jobs, version, ratio=None, clock=None, only=None):
    """{"GRAPH": {model: {pair: split}}, "GPIPE": ..., "PRED": {model: {pair: ms}}}"""
    out = {"GRAPH": {}, "GPIPE": {}, "PRED": {}}
    for gpu, lane in enumerate(lane_jobs):
        for model, pair in lane:
            pair = tuple(pair)
            if only and pair not in only:
                continue
            cfg = config_for(sets[gpu], model, version, ratio, clock)
            gs, _ = g.optimize_placement(cfg, *pair)
            ps, _ = gp.optimize_placement(cfg, *pair)
            steps = g.prepare(cfg, *pair, cfg["samples"])
            out["GRAPH"].setdefault(model, {})[pair] = [int(x) for x in gs]
            out["GPIPE"].setdefault(model, {})[pair] = [int(x) for x in ps]
            out["PRED"].setdefault(model, {})[pair] = round(g.evaluate(list(gs), steps, cfg), 1)
    return out


def check(p):
    """Every pick has 4 ranks, the model's layers, >= 1 on every rank, and fits in memory."""
    bad = []
    for name in ("GRAPH", "GPIPE"):
        for model, d in p[name].items():
            shape = memory_limits.REFERENCE_SHAPES[model]
            mm = memory_limits.MemoryModel(shape)
            for pair, s in d.items():
                if len(s) != 4 or sum(s) != shape["L"] or min(s) < 1 or mm.oom_ranks(s, *pair, SLICE_GB):
                    bad.append(f"{name} {model} {pair} {s}")
    return bad


def write_picks(path, primary, v1, v2, ratio, clock, sources):
    use = v2 if primary == "v2" else v1
    with open(path, "w") as f:
        f.write('"""S1 frozen ILP picks, written by s1_freeze.py before stage A\'s data was opened.\n'
                f'PRIMARY = {primary!r}; GRAPH / GPIPE are its picks (read by s1_lists.py stage B)."""\n\n')
        f.write(f"PRIMARY = {primary!r}\nLAUNCH_RATIO = {ratio!r}\nCLOCK_MODEL = {clock!r}\nSOURCES = {sources!r}\n\n")
        for name, d in (("GRAPH", use["GRAPH"]), ("GPIPE", use["GPIPE"]), ("GRAPH_V1", v1["GRAPH"]), ("GPIPE_V1", v1["GPIPE"]),
                        ("PRED_V1", v1["PRED"])) + ((("GRAPH_V2", v2["GRAPH"]), ("GPIPE_V2", v2["GPIPE"]), ("PRED_V2", v2["PRED"]))
                                                    if v2 else ()):
            f.write(f"{name} = {{\n")
            for model, pairs in d.items():
                f.write(f"    {model!r}: {{\n")
                for pair, v in pairs.items():
                    f.write(f"        {pair}: {v!r},\n")
                f.write("    },\n")
            f.write("}\n\n")


def main(config=None):
    CONFIG = config or dict(
        probes="~/Desktop/AP/logs/s1_probes",  # the export: probes_s1_gpu0..3, probes_s1_launch, probes_s1_cpu
        stage_a_module="s1_stageA_split_order",  # which GPU each (model, pair) ran on
        primary="v1",  # "v2" only if wip/ilp_v2_validate.py passes, decided before stage A's data is opened
        launch_method="deep_real",
        write_sets=True,  # the probe sets as mig_pp/milp/probe_sets/mig-s-1-gpu<N>.json
        sets_dir=os.path.join(HERE, "mig_pp", "milp", "probe_sets"),
        out=os.path.join(HERE, "s1_picks.py"),
        only_pairs=None,  # tests: a subset of the pairs
    )
    c = CONFIG
    if c["primary"] not in ("v1", "v2"):  # typed by hand: "V2" would label v1's picks as v2
        raise SystemExit(f"NO PICKS WRITTEN: primary must be 'v1' or 'v2', not {c['primary']!r}")
    root = os.path.expanduser(c["probes"])
    mod = importlib.import_module(c["stage_a_module"])
    sets = []
    for gpu in range(len(mod.LANE_JOBS)):
        s = probe_constants.from_probes(os.path.join(root, f"probes_s1_gpu{gpu}"),
                                        expect_slices=probe_constants.SXM4_SLICES)
        sets.append(s)
        if c["write_sets"]:
            probe_constants.save(s, os.path.join(c["sets_dir"], f"mig-s-1-gpu{gpu}.json"))
    launch_json = os.path.join(root, "probes_s1_launch", "constants_launch_v72.json")
    cpu_json = os.path.join(root, "probes_s1_cpu", "probe_cpu_interactions.json")
    ratio, deep_ok = launch_ratio(launch_json, c["launch_method"]) if os.path.exists(launch_json) else (None, None)
    if ratio is not None and (deep_ok is None or deep_ok < DEEP_OK_MIN):
        print(f"probe v7.2 inconclusive: queue deep in {deep_ok} of stacks (< {DEEP_OK_MIN}); v2 not built")
        ratio = None
    clock = clock_model(cpu_json) if os.path.exists(cpu_json) else None
    if c["primary"] == "v2" and (ratio is None or clock is None):
        raise SystemExit("NO PICKS WRITTEN: primary v2 needs probes_s1_launch and probes_s1_cpu")
    only = set(map(tuple, c["only_pairs"])) if c["only_pairs"] else None
    v1 = picks(sets, mod.LANE_JOBS, "v1", only=only)
    v2 = picks(sets, mod.LANE_JOBS, "v2", ratio, clock, only) if ratio is not None and clock is not None else None
    bad = check(v1) + (check(v2) if v2 else [])
    if bad:
        raise SystemExit("NO PICKS WRITTEN, picks outside the space:\n  " + "\n  ".join(bad))
    print(f"launch ratio ({c['launch_method']} / shallow): {ratio}; clock model (slow factor, thresholds): {clock}")
    for model in v1["GRAPH"]:
        for pair in v1["GRAPH"][model]:
            row = f"{model:12} {str(pair):9} v1 graph {v1['GRAPH'][model][pair]} gpipe {v1['GPIPE'][model][pair]}"
            if v2:
                row += f" | v2 graph {v2['GRAPH'][model][pair]} gpipe {v2['GPIPE'][model][pair]}"
            print(row)
    sources = dict(probes=root, sets=[f"mig-s-1-gpu{i}" for i in range(len(sets))], launch=launch_json if ratio else None,
                   cpu=cpu_json if clock else None)
    write_picks(c["out"], c["primary"], v1, v2, ratio, clock, sources)
    print(f"\nwrote {c['out']} (PRIMARY {c['primary']})")


if __name__ == "__main__":
    main()
