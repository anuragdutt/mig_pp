"""
Recompute every frozen pick in results/picks/ with the ILPs and check it is unchanged: the graph ILP
(v1) and the GPipe ILP on the probe set each pick was frozen on. Reads no measurement.

The frozen setup (v1): probe set of the slice's GPU (mig_pp/milp/probe_sets/), kernel-boundary gap
mode "live", no CPU thread-pool term (1 thread per rank), seq_len 64, max_new_tokens 512, 8 decode
steps sampled, at least 1 decoder layer on every rank, exact MILP.

Needs PuLP < 3. Edit CONFIG in main(), then:
    PYTHONPATH=<pulplib> .venv/bin/python results/freeze.py
"""

import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "mig_pp", "milp"), os.path.join(HERE, "..")]
import gpipe_placement as gp  # noqa: E402
import graph_placement as g  # noqa: E402
import hardware_constants as h  # noqa: E402

CARD = {"A100-PCIE-40GB": "A100-40GB", "A100-SXM4-80GB": "A100-80GB"}  # names graph_placement uses


def frozen_config(setup, model, probe_set):
    constants = {k: v for k, v in h.CONSTANTS[probe_set].items() if not k.startswith(("recv_copy_pool", "pool_"))}
    constants["gap_mode"] = "live"
    return dict(model=model, slice_gb=setup["slice_gb"], card=CARD[setup["card"]], seq_len=64,
                max_new_tokens=512, samples=8, min_last_rank_layers=1, clock="fast", constants=constants)


def check(module):
    """[(model, pair, which, frozen, recomputed)] for every pick that differs."""
    bad = []
    for model, pairs in module.PICKS.items():
        for pair, p in pairs.items():
            cfg = frozen_config(module.SETUP, model, p["probe_set"])
            got = {"graph": [int(x) for x in g.optimize_placement(cfg, *pair)[0]],
                   "gpipe": [int(x) for x in gp.optimize_placement(cfg, *pair)[0]]}
            bad += [(model, pair, k, p[k], got[k]) for k in ("graph", "gpipe") if got[k] != p[k]]
    return bad


def main():
    CONFIG = dict(
        picks=["pcie_vicuna_7b", "pcie_mistral_7b", "pcie_qwen_7b", "pcie_llama_7b", "sxm4_s1", "sxm4_fresh"],
    )
    sys.path.insert(0, os.path.join(HERE, "picks"))
    failed = 0
    for name in CONFIG["picks"]:
        module = importlib.import_module(name)
        n = sum(len(v) for v in module.PICKS.values())
        bad = check(module)
        failed += len(bad)
        print(f"{name}: {n} pairs, {'all picks unchanged' if not bad else f'{len(bad)} picks DIFFER'}")
        for model, pair, which, frozen, got in bad:
            print(f"   {model} {pair} {which}: frozen {frozen}, now {got}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
