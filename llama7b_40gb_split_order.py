"""Llama-2-7B step-1 split lists (P3 on mig5, 20/10/5/5), user 2026-12-01: Mistral-7B's step-1 list
(mistral7b_40gb_split_order, both models 32 layers) minus the splits memory_limits predicts do not fit
for Llama-2-7B. Llama has full multi-head attention (32 KV heads; Mistral 8), so its KV cache is 4x
larger: rank 0 with 28-29 layers does not fit at batch 32 ((32,16), (32,8), (32,4), (32,2): 4 splits
each). 136 splits at the other 5 pairs, 132 at those 4: 1,208 in all. Predicted infeasible, never run."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "mig_pp", "milp"))
import memory_limits  # noqa: E402
import mistral7b_40gb_split_order as _m  # noqa: E402

LAYERS = 32
SLICE_GB = [20, 10, 5, 5]
PAIRS = _m.PAIRS
_MM = memory_limits.MemoryModel(memory_limits.REFERENCE_SHAPES["llama_7b"])
ALL = {pair: [list(s) for s in _m.ALL[pair] if not _MM.oom_ranks(list(s), *pair, SLICE_GB)] for pair in PAIRS}
