"""
Qwen2.5-7B on one A100-PCIE-40GB, 20/10/5/5, P3 step 1 (user, 2026-11-28): the split list, the same
101 splits at every pair. Mistral-7B's step-1 rule (mistral7b_40gb_split_order.py) scaled to Qwen's
28 layers; built from rules, never from measured data. Every rank holds >= 1 decoder layer, as for
every model (SCORING.md, "Search space"; user, 2026-11-28):

1. CORE (86): every split of 28 layers within layer caps [24, 12, 5, 3] under the sweep's ordering
   rule r0 > r1 > r2 >= r3 (experiment_config.generate_layer_splits, min_last_rank_layers 1). Caps
   as Mistral's [28, 12, 5, 5]: rank 0 = layers - 4, rank 1 = 12, rank 2 = the 5GB slice's 5;
   rank 3 = 3, all a 5GB slice holds beside Qwen's 152k-vocab output head (layer_limits.py).
2. RANK0_HEAVY (15): every split with 22-25 layers on rank 0 (Mistral's 26-29 = layers - 6 ..
   layers - 3, the most rank 0 can hold with >= 1 layer on each other rank), >= 1 layer on every
   other rank, that CORE leaves out and that fits in memory at every pair.

Run order: CORE in generate_layer_splits order (balanced to rank-0 heavy), then RANK0_HEAVY by
rank 0 descending.
"""

import experiment_config as ec
import memory_limits

LAYERS = 28
SLICE_GB = [20, 10, 5, 5]
CORE_CAPS = [24, 12, 5, 3]
RANK0_HEAVY_MIN = LAYERS - 6
PAIRS = [(8, 4), (16, 8), (32, 16), (8, 2), (16, 4), (32, 8), (16, 2), (32, 4), (32, 2)]


def core_splits():
    return ec.generate_layer_splits(LAYERS, CORE_CAPS, SLICE_GB, True, 1)


def rank0_heavy_splits(core):
    """Splits with RANK0_HEAVY_MIN..LAYERS-3 layers on rank 0, >= 1 on every other rank, not in
    core, fitting in memory at every pair."""
    mm = memory_limits.MemoryModel(memory_limits.REFERENCE_SHAPES["qwen_7b"])
    out = []
    for r0 in range(LAYERS - 3, RANK0_HEAVY_MIN - 1, -1):
        rest = LAYERS - r0
        for r1 in range(rest - 2, 0, -1):
            for r2 in range(rest - r1 - 1, 0, -1):
                s = [r0, r1, r2, rest - r1 - r2]
                if s not in core and s not in out and not any(mm.oom_ranks(s, *p, SLICE_GB) for p in PAIRS):
                    out.append(s)
    return out


def all_splits():
    core = core_splits()
    return core + rank0_heavy_splits(core)


ALL = {pair: all_splits() for pair in PAIRS}
