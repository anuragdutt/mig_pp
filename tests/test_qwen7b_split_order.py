"""P3 Qwen2.5-7B step-1 list (qwen7b_40gb_split_order.py): Mistral-7B's rule scaled to 28 layers.

    .venv/bin/python -m unittest tests/test_qwen7b_split_order.py -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import memory_limits as ml  # noqa: E402
import qwen7b_40gb_split_order as q  # noqa: E402


class SplitList(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(q.core_splits()), 86)
        self.assertEqual(set(q.ALL), set(q.PAIRS))
        for pair, splits in q.ALL.items():
            self.assertEqual(len(splits), 101, pair)
            self.assertEqual(len({tuple(s) for s in splits}), 101, f"duplicates at {pair}")

    def test_every_split_is_valid(self):
        for s in q.ALL[q.PAIRS[0]]:
            self.assertEqual((len(s), sum(s)), (4, 28), s)
            self.assertTrue(min(s) >= 1, s)  # every rank >= 1 decoder layer (SCORING.md, "Search space")

    def test_core_rule_and_caps(self):
        for s in q.core_splits():
            self.assertTrue(s[0] > s[1] > s[2] >= s[3], s)
            self.assertTrue(all(x <= c for x, c in zip(s, [24, 12, 5, 3])), s)

    def test_rank0_22_to_25_complete_where_it_fits(self):
        have = {tuple(s) for s in q.ALL[q.PAIRS[0]]}
        want = {(a, b, c, 28 - a - b - c) for a in range(22, 26) for b in range(1, 28)
                for c in range(1, 28) if 28 - a - b - c >= 1}
        self.assertEqual(want - have, {(22, 1, 1, 4)})  # rank 3 holds 3 at most beside the head
        self.assertEqual(max(s[0] for s in have), 25)

    def test_fits_in_memory_everywhere(self):
        mm = ml.MemoryModel(ml.REFERENCE_SHAPES["qwen_7b"])
        for pair, splits in q.ALL.items():
            self.assertEqual([s for s in splits if mm.oom_ranks(s, *pair, q.SLICE_GB)], [], pair)


if __name__ == "__main__":
    unittest.main()
