"""
Qwen2.5-7B freeze on mig5 (P3, 20/10/5/5), after probe v7.2 on mig5 and before Qwen's step-1 data is
opened: the graph ILP's and the GPipe ILP's picks at the 9 pairs. Writes qwen7b_picks.py (GRAPH / GPIPE
= the primary version, read by runb_lists.py; GRAPH_V1 / GPIPE_V1 / GRAPH_V2 / GPIPE_V2 for the record,
each version's picks measured in step 2). Never reads a benchmark result.

  v1  the frozen setup, as Mistral-7B (SCORING.md): probe set mig5, live kernel-boundary gap, no pool
      term, clock="fast", samples 8, >= 1 layer on every rank, exact search
  v2  v1 + launch measured with a deep GPU queue (mig5's probe v7.2: launch_us x the median deep_real /
      shallow ratio; only if the queue stayed deep in >= 90% of stacks, s1_freeze.DEEP_OK_MIN). No clock
      mode: mig5 runs the performance governor (as set C of wip/ilp_v2_validate.py). GPIPE_V2 likewise.
      The probe export must exist (else nothing is written); only a completed probe below the deep-queue
      threshold continues with v1 alone.

PRIMARY = S1's decision (wip/ilp_v2_validate.py at the S1 handoff; SCORING.md): the same version for
every model. Needs PuLP < 3 (as the ILP tests).

Edit CONFIG in main(), then:  PYTHONPATH=<pulplib> .venv/bin/python qwen7b_freeze.py

The staged qwen7b_picks.py (2026-11-30, 4:54 pm EST) is v1 only: probe v7.2 was skipped on the user's
call (GPU time). It regenerates with CONFIG skip_launch_probe=True:
  PYTHONPATH=<pulplib> .venv/bin/python -c "import qwen7b_freeze as q; q.main(dict(launch_json=None,
      launch_method='deep_real', primary='v1', skip_launch_probe=True, out=q.os.path.join(q.HERE, 'qwen7b_picks.py')))"
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "mig_pp", "milp"), HERE]
import gpipe_placement as gp  # noqa: E402
import graph_placement as g  # noqa: E402
import hardware_constants as h  # noqa: E402
import memory_limits  # noqa: E402
import runb_lists as rl  # noqa: E402
import s1_freeze  # noqa: E402

MODEL = "qwen_7b"
SKIPPED = ("mig5 probe set v7.1; v1 only, frozen 2026-11-30 before step-1 data was read; "
           "probe v7.2 not run (user: no wait), so no v2")
SLICE_GB = [20, 10, 5, 5]


def config_for(version, ratio=None):
    c = {k: v for k, v in h.CONSTANTS["mig5"].items() if not k.startswith(("recv_copy_pool", "pool_"))}
    c["gap_mode"] = "live"
    if version == "v2":
        c["launch_us"] = h.CONSTANTS["mig5"]["launch_us"] * ratio
    return dict(model=MODEL, slice_gb=SLICE_GB, card="A100-40GB", seq_len=64, max_new_tokens=512, samples=8,
                min_last_rank_layers=1, clock="fast", constants=c)


def picks(version, ratio=None):
    cfg = config_for(version, ratio)
    out = {"GRAPH": {}, "GPIPE": {}, "PRED": {}}
    for pair in rl.PAIRS:
        gs, _ = g.optimize_placement(cfg, *pair)
        ps, _ = gp.optimize_placement(cfg, *pair)
        out["GRAPH"][pair] = [int(x) for x in gs]
        out["GPIPE"][pair] = [int(x) for x in ps]
        out["PRED"][pair] = round(g.predict_ms(cfg, out["GRAPH"][pair], *pair), 1)
    return out


def check(p):
    """Every pick: 4 ranks, 28 layers, >= 1 on every rank, fits in memory."""
    mm = memory_limits.MemoryModel(memory_limits.REFERENCE_SHAPES[MODEL])
    L = memory_limits.REFERENCE_SHAPES[MODEL]["L"]
    return [f"{name} {pair} {s}" for name in ("GRAPH", "GPIPE") for pair, s in p[name].items()
            if len(s) != 4 or sum(s) != L or min(s) < 1 or mm.oom_ranks(s, *pair, SLICE_GB)]


def write_picks(path, primary, v1, v2, ratio, source):
    use = v2 if primary == "v2" else v1
    tables = [("GRAPH", use["GRAPH"]), ("GPIPE", use["GPIPE"]), ("GRAPH_V1", v1["GRAPH"]), ("GPIPE_V1", v1["GPIPE"]),
              ("PRED_V1", v1["PRED"])]
    if v2:
        tables += [("GRAPH_V2", v2["GRAPH"]), ("GPIPE_V2", v2["GPIPE"]), ("PRED_V2", v2["PRED"])]
    with open(path, "w") as f:
        f.write('"""Qwen2.5-7B frozen ILP picks (mig5, 20/10/5/5), written by qwen7b_freeze.py before Qwen\'s\n'
                f'step-1 data was opened. PRIMARY = {primary!r}; GRAPH / GPIPE are its picks."""\n\n')
        f.write(f"PRIMARY = {primary!r}\nLAUNCH_RATIO = {ratio!r}\nSOURCE = {source!r}\n\n")
        for name, d in tables:
            f.write(f"{name} = {{\n")
            for pair, v in d.items():
                f.write(f"    {pair}: {v!r},\n")
            f.write("}\n\n")


def main(config=None):
    CONFIG = config or dict(
        launch_json="~/Desktop/AP/logs/probes_v72_launch_mig5/constants_launch_v72.json",  # mig5's probe v7.2
        launch_method="deep_real",
        primary="v1",  # S1's decision (wip/ilp_v2_validate.py), the same for every model
        out=os.path.join(HERE, "qwen7b_picks.py"),
        skip_launch_probe=False,  # True: v1 only, no probe v7.2 read (explicit; a missing file still stops)
    )
    c = CONFIG
    if c["primary"] not in ("v1", "v2"):  # typed by hand: "V2" would label v1's picks as v2
        raise SystemExit(f"NO PICKS WRITTEN: primary must be 'v1' or 'v2', not {c['primary']!r}")
    if c.get("skip_launch_probe"):
        if c["primary"] != "v1":
            raise SystemExit("NO PICKS WRITTEN: skip_launch_probe needs primary 'v1'")
        v1 = picks("v1")
        bad = check(v1)
        if bad:
            raise SystemExit("NO PICKS WRITTEN, picks outside the space:\n  " + "\n  ".join(bad))
        write_picks(c["out"], "v1", v1, None, None, SKIPPED)
        print(f"wrote {c['out']} (PRIMARY v1, probe v7.2 skipped: no v2)")
        return
    path = os.path.expanduser(c["launch_json"])
    if not os.path.exists(path):  # a typo must not turn into a quiet v1-only freeze
        raise SystemExit(f"NO PICKS WRITTEN: no probe v7.2 export at {path}")
    ratio, deep_ok = s1_freeze.launch_ratio(path, c["launch_method"])
    if ratio is not None and (deep_ok is None or deep_ok < s1_freeze.DEEP_OK_MIN):
        print(f"probe v7.2 inconclusive: queue deep in {deep_ok} of stacks (< {s1_freeze.DEEP_OK_MIN}); v2 not built")
        ratio = None
    if c["primary"] == "v2" and ratio is None:
        raise SystemExit(f"NO PICKS WRITTEN: primary v2 needs mig5's probe v7.2 ({path})")
    v1 = picks("v1")
    v2 = picks("v2", ratio) if ratio is not None else None
    bad = check(v1) + (check(v2) if v2 else [])
    if bad:
        raise SystemExit("NO PICKS WRITTEN, picks outside the space:\n  " + "\n  ".join(bad))
    print(f"launch ratio ({c['launch_method']} / shallow): {ratio}")
    for pair in rl.PAIRS:
        row = f"{str(pair):9} v1 graph {v1['GRAPH'][pair]} gpipe {v1['GPIPE'][pair]}"
        print(row + (f" | v2 graph {v2['GRAPH'][pair]} gpipe {v2['GPIPE'][pair]}" if v2 else ""))
    write_picks(c["out"], c["primary"], v1, v2, ratio, path if ratio is not None else None)
    print(f"\nwrote {c['out']} (PRIMARY {c['primary']})")


if __name__ == "__main__":
    main()
