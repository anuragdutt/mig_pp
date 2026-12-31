"""
Measured hardware constants for the layer-placement ILPs (graph_placement.py, gpipe_placement.py).

Probe sets, named by box (e.g. "mig5"): run the probes on the box (measure_constants_cpu.py and
measure_constants_mig.py), export the folder, run probe_constants.py on it; it writes
probe_sets/<box>.json, loaded below as CONSTANTS["<box>"]. Their slices hold generic GPU primitives
with their measured points, from which graph_placement composes every GPU time (layer_ops). Pick one
in an ILP's CONFIG:

    constants=dict(hardware_constants.CONSTANTS["<box>"], gap_mode="live")

The sets:
    mig5            A100-PCIE-40GB, MIG 20/10/5/5 (probe v7.1): the PCIe picks
    mig-s-1-gpu0-3  A100-SXM4-80GB, MIG 40/20/10/10, one set per GPU: the SXM4 picks

New cards go into MEMORY_SLICES.
"""

import glob
import json
import os

CONSTANTS = {}

# slice GB -> memory slices of 8 on each card. NVIDIA MIG docs: each memory slice is 1/8 of
# the card's memory capacity AND bandwidth (3g.40gb = 4/8 memory, 3/7 SMs), so bandwidth
# follows memory slices, not GPCs.
MEMORY_SLICES = {
    "A100-40GB": {5: 1, 10: 2, 20: 4, 40: 8},
    "A100-80GB": {10: 1, 20: 2, 40: 4, 80: 8},
}


# ---------------------------------------------------------------------------
# Probe sets, one JSON per box, written by probe_constants.py
# ---------------------------------------------------------------------------
def _load_probe_sets():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_sets")
    for path in sorted(glob.glob(os.path.join(here, "*.json"))):
        with open(path) as f:
            s = json.load(f)
        s["slices"] = {int(gb): prims for gb, prims in s["slices"].items()}
        CONSTANTS[os.path.splitext(os.path.basename(path))[0]] = s


_load_probe_sets()
