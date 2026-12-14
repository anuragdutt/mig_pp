"""S2 run 1, the committed 24-pair list (s2_fresh24_split_order.py)."""
import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "mig_pp", "milp")]
import memory_limits as ml  # noqa: E402
import s2_fresh24_split_order as m  # noqa: E402
import s2_lists  # noqa: E402

LATER = {("mistral_24b", (24, 2))}


class Fresh24(unittest.TestCase):
    def test_every_pair_runs_once_and_the_rest_is_named(self):
        jobs = [(k, p) for lane in m.LANE_JOBS for k, p in lane]
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertEqual(set(jobs) | LATER, {(k, p) for k in m.PICKS for p in s2_lists.PAIRS})
        self.assertEqual(len(m.LANES), 4)  # one lane per LANES entry: fewer would drop jobs silently
        self.assertTrue(all(m.ALL[k] for k in m.LANES))

    def test_every_pick_is_measured_and_every_split_fits(self):
        for lane in m.LANE_JOBS:
            for k, p in lane:
                splits = m.ALL[k][p]
                self.assertEqual(set(m.PICKS[k][p]), {"v1", "control1", "control2", "v11", "v12", "gpipe"})
                for name, s in m.PICKS[k][p].items():
                    self.assertIn(s, splits, f"{k} {p} {name}")
                mm = ml.MemoryModel(ml.REFERENCE_SHAPES[k], 64, 512)
                for s in splits:
                    self.assertEqual(sum(s), ml.REFERENCE_SHAPES[k]["L"])
                    self.assertFalse(min(s) < 1 or mm.oom_ranks(list(s), *p, [40, 20, 10, 10]), f"{k} {p} {s}")


if __name__ == "__main__":
    unittest.main()
