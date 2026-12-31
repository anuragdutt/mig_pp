"""The frozen ILP (v1): its pre-registered Mistral-7B picks and their predicted seconds must not change
silently (docs/results.md, Mistral-7B blind test, frozen 2026-11-26: probe set mig5, live kernel-boundary
gap, exact search). Every other frozen pick is checked by results/freeze.py (tests/test_results.py).
Needs PuLP < 3.

    PYTHONPATH=<scratch>/pulplib .venv/bin/python -m unittest tests/test_frozen_picks.py -v
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "mig_pp", "milp"), os.path.join(HERE, "..")]

try:
    import graph_placement as g
    import gpipe_placement as gp
    import hardware_constants as h
except ImportError as err:  # no PuLP here
    g = None
    SKIP = str(err)


def config(probe_set, gap_mode):
    return dict(model="vicuna_7b", slice_gb=[20, 10, 5, 5], card="A100-40GB", seq_len=64, max_new_tokens=512,
                samples=8, min_last_rank_layers=1, constants=dict(h.CONSTANTS[probe_set], gap_mode=gap_mode))


@unittest.skipIf(g is None, "PuLP not importable")
class FrozenPicks(unittest.TestCase):
    def test_mistral_preregistered(self):
        cfg = dict(config("mig5", "live"), model="mistral_7b")
        graph = {(8, 4): [27, 3, 1, 1], (16, 8): [27, 3, 1, 1], (32, 16): [26, 4, 1, 1],
                 (8, 2): [19, 9, 3, 1], (16, 4): [19, 9, 3, 1], (32, 8): [20, 8, 3, 1],
                 (16, 2): [16, 9, 4, 3], (32, 4): [17, 9, 4, 2], (32, 2): [16, 9, 4, 3]}
        gpipe = {(8, 4): [20, 10, 1, 1], (16, 8): [20, 10, 1, 1], (32, 16): [20, 10, 1, 1],
                 (8, 2): [16, 9, 3, 4], (16, 4): [18, 10, 1, 3], (32, 8): [18, 10, 3, 1],
                 (16, 2): [16, 9, 3, 4], (32, 4): [16, 9, 3, 4], (32, 2): [16, 9, 3, 4]}
        graph_s = {(8, 4): 31.00, (16, 8): 31.81, (32, 16): 34.69, (8, 2): 49.89, (16, 4): 50.40,
                   (32, 8): 51.56, (16, 2): 77.34, (32, 4): 78.53, (32, 2): 130.27}
        for pair in graph:
            pick, _ = g.optimize_placement(cfg, *pair)
            self.assertEqual(list(pick), graph[pair], pair)
            self.assertAlmostEqual(g.predict_ms(cfg, list(pick), *pair) / 1000, graph_s[pair], places=2)
            gpick, _ = gp.optimize_placement(cfg, *pair)
            self.assertEqual(list(gpick), gpipe[pair], pair)

    def test_gap_adds_time(self):
        # the gap only adds GPU time: with it, every rank's composed time is at least as large
        with_gap, no_gap = config("mig5", "live"), config("mig5", None)
        for s in ([21, 8, 2, 1], [16, 8, 4, 4], [28, 2, 1, 1]):
            self.assertGreater(g.predict_ms(with_gap, s, 32, 16), g.predict_ms(no_gap, s, 32, 16), s)


if __name__ == "__main__":
    unittest.main()
