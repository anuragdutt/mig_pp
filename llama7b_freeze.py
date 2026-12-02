"""
Llama-2-7B freeze on mig5 (P3, 20/10/5/5), before any Llama step-1 data reaches the Mac: the graph
ILP's and the GPipe ILP's picks at the 9 pairs. Writes llama7b_picks.py (GRAPH / GPIPE = the scored
picks; GRAPH_V1 / GPIPE_V1 / PRED_V1 for the record). Never reads a benchmark result.

  v1  the frozen setup, as Mistral-7B and Qwen2.5-7B (SCORING.md): probe set mig5 (v7.1), live
      kernel-boundary gap, no pool term, clock="fast", samples 8, >= 1 layer on every rank, exact search

v1 only: S1's decision (the same version for every model); no v2 was built for any model. Llama-2-7B
has Vicuna-7B's shapes (memory_limits.REFERENCE_SHAPES), so its picks equal Vicuna-7B's under the same
setup; main() checks that and stops if not. Needs PuLP < 3 (as the ILP tests).

    PYTHONPATH=<pulplib> .venv/bin/python llama7b_freeze.py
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

MODEL = "llama_7b"
SLICE_GB = [20, 10, 5, 5]
SOURCE = "mig5 probe set v7.1; v1 only (S1's decision); frozen 2026-12-02 before any Llama step-1 data reached the Mac"


def config_for(model):
    c = {k: v for k, v in h.CONSTANTS["mig5"].items() if not k.startswith(("recv_copy_pool", "pool_"))}
    c["gap_mode"] = "live"
    return dict(model=model, slice_gb=SLICE_GB, card="A100-40GB", seq_len=64, max_new_tokens=512, samples=8,
                min_last_rank_layers=1, clock="fast", constants=c)


def picks(model):
    cfg = config_for(model)
    out = {"GRAPH": {}, "GPIPE": {}, "PRED": {}}
    for pair in rl.PAIRS:
        gs, _ = g.optimize_placement(cfg, *pair)
        ps, _ = gp.optimize_placement(cfg, *pair)
        out["GRAPH"][pair] = [int(x) for x in gs]
        out["GPIPE"][pair] = [int(x) for x in ps]
        out["PRED"][pair] = round(g.predict_ms(cfg, out["GRAPH"][pair], *pair), 1)
    return out


def check(p):
    """Every pick: 4 ranks, 32 layers, >= 1 on every rank, fits in memory."""
    mm = memory_limits.MemoryModel(memory_limits.REFERENCE_SHAPES[MODEL])
    L = memory_limits.REFERENCE_SHAPES[MODEL]["L"]
    return [f"{name} {pair} {s}" for name in ("GRAPH", "GPIPE") for pair, s in p[name].items()
            if len(s) != 4 or sum(s) != L or min(s) < 1 or mm.oom_ranks(s, *pair, SLICE_GB)]


def write_picks(path, v1):
    tables = [("GRAPH", v1["GRAPH"]), ("GPIPE", v1["GPIPE"]), ("GRAPH_V1", v1["GRAPH"]), ("GPIPE_V1", v1["GPIPE"]),
              ("PRED_V1", v1["PRED"])]
    with open(path, "w") as f:
        f.write('"""Llama-2-7B frozen ILP picks (mig5, 20/10/5/5), written by llama7b_freeze.py before any\n'
                'Llama step-1 data reached the Mac. PRIMARY = \'v1\'; GRAPH / GPIPE are its picks."""\n\n')
        f.write(f"PRIMARY = 'v1'\nLAUNCH_RATIO = None\nSOURCE = {SOURCE!r}\n\n")
        for name, d in tables:
            f.write(f"{name} = {{\n")
            for pair, v in d.items():
                f.write(f"    {pair}: {v!r},\n")
            f.write("}\n\n")


def main(config=None):
    CONFIG = config or dict(out=os.path.join(HERE, "llama7b_picks.py"))
    c = CONFIG
    v1 = picks(MODEL)
    bad = check(v1)
    if bad:
        raise SystemExit("NO PICKS WRITTEN, picks outside the space:\n  " + "\n  ".join(bad))
    twin = picks("vicuna_7b")  # same shapes: any difference means the setup is not what this file says
    if twin["GRAPH"] != v1["GRAPH"] or twin["GPIPE"] != v1["GPIPE"]:
        raise SystemExit(f"NO PICKS WRITTEN: Llama-2-7B picks differ from Vicuna-7B's ({v1} vs {twin})")
    for pair in rl.PAIRS:
        print(f"{str(pair):9} graph {v1['GRAPH'][pair]} ({v1['PRED'][pair] / 1000:.2f} s)  gpipe {v1['GPIPE'][pair]}")
    write_picks(c["out"], v1)
    print(f"\nwrote {c['out']} (PRIMARY v1)")


if __name__ == "__main__":
    main()
