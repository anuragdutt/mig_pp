"""S2 run 1 / run 2: the two balanced stages that keep all four GPUs busy.

run_parallel.sh waits for every lane before a stage returns (run_parallel.sh:156), so a stage costs
its slowest lane. The first design put all of stage C beside the fresh pairs in one stage; GPU 2
then finished its 5.4 h of fresh pairs and idled ~8 h waiting for GPU 0, and the whole plan ran
2.9 h past the lease. These tests hold the properties that fix: lanes end together, nothing is
measured twice or dropped, each pair stays on its own GPU, and a module that no longer matches its
source modules is refused rather than run.
"""
import importlib
import os
import re
import sys
import types
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO]
import s2_combined_lists as sl  # noqa: E402

MEDIANS = None  # filled in setUpModule: sizing comes from the S1 exports


def setUpModule():
    global MEDIANS
    try:
        MEDIANS = sl.read_medians("~/Desktop/AP/logs")
    except SystemExit as e:  # no exports on this machine
        raise unittest.SkipTest(str(e))


def fake(lanes, lane_jobs, splits):
    m = types.ModuleType("fake")
    m.LANES, m.LANE_JOBS, m.ALL = lanes, lane_jobs, splits
    return m


class SplitRuns(unittest.TestCase):
    """The run 1 / run 2 division, on modules whose right answer is obvious by eye."""

    def setUp(self):
        self.fresh = fake(["qwen_14b"] * 4, [[], [], [("qwen_14b", (24, 8))], []],
                          {"qwen_14b": {(24, 8): [[1, 1, 1, 1]] * 10}})
        self.stagec = fake(["vicuna_13b", "llama_13b", "qwen_14b", "mistral_24b"],
                           [[("vicuna_13b", (8, 2)), ("vicuna_13b", (16, 2))], [("llama_13b", (8, 2))],
                            [("qwen_14b", (16, 4))], [("mistral_24b", (8, 2))]],
                           {"vicuna_13b": {(8, 2): [[3, 1, 1, 1]] * 10, (16, 2): [[3, 2, 1, 1]] * 10},
                            "llama_13b": {(8, 2): [[4, 1, 1, 1]] * 10},
                            "qwen_14b": {(16, 4): [[5, 1, 1, 1]] * 10},
                            "mistral_24b": {(8, 2): [[6, 1, 1, 1]] * 10}})
        self.med = {m: {p: 10.0 for p in d} for m, d in self.stagec.ALL.items()}
        self.med["qwen_14b"][(24, 8)] = 10.0

    def test_gpu2s_stage_c_all_falls_to_run_2(self):
        """GPU 2 runs the fresh pairs in run 1, so its own stage C cannot also be in run 1."""
        r1, r2 = sl.split_runs(self.fresh, self.stagec, self.med)
        self.assertEqual(r1[2], [])
        self.assertEqual(r2[2], [("qwen_14b", (16, 4))])

    def test_run_1_fits_the_fresh_pair_budget(self):
        """Every other lane's run 1 must fit inside the fresh-pair lane's own length, or that lane
        becomes the barrier and GPU 2 waits -- the bug this design exists to fix."""
        r1, _ = sl.split_runs(self.fresh, self.stagec, self.med)
        budget = sum(sl.pair_hours(self.fresh, m, p, self.med)
                     for m, p in self.fresh.LANE_JOBS[sl.FRESH_GPU])
        for gpu, lane in r1.items():
            if gpu == sl.FRESH_GPU:
                continue
            h = sum(sl.pair_hours(self.stagec, m, p, self.med) for m, p in lane)
            self.assertLessEqual(h, budget + 1e-9, f"GPU {gpu} overruns run 1's budget")

    def test_nothing_is_lost_between_the_runs(self):
        r1, r2 = sl.split_runs(self.fresh, self.stagec, self.med)
        for gpu, lane in enumerate(self.stagec.LANE_JOBS):
            self.assertEqual(sorted(r1[gpu] + r2[gpu]), sorted(lane))

    def test_nothing_is_in_both_runs(self):
        r1, r2 = sl.split_runs(self.fresh, self.stagec, self.med)
        for gpu in r1:
            self.assertEqual(set(r1[gpu]) & set(r2[gpu]), set())

    def test_each_run_keeps_the_source_order(self):
        """--stop-at cuts the tail, and the source modules order each lane cheapest-first."""
        r1, r2 = sl.split_runs(self.fresh, self.stagec, self.med)
        for gpu, lane in enumerate(self.stagec.LANE_JOBS):
            for part in (r1[gpu], r2[gpu]):
                self.assertEqual(part, [mp for mp in lane if mp in part])


class Estimate(unittest.TestCase):
    def test_a_fresh_pair_is_estimated_not_looked_up(self):
        """The fresh pairs have never been measured, so sizing has to interpolate; a KeyError here
        is what the first version did."""
        med = {"qwen_14b": {(32, 8): 100.0}}
        self.assertAlmostEqual(sl.estimate_s("qwen_14b", (64, 8), med), 200.0)

    def test_a_measured_pair_is_used_as_is(self):
        med = {"qwen_14b": {(32, 8): 100.0}}
        self.assertEqual(sl.estimate_s("qwen_14b", (32, 8), med), 100.0)


# Modules / Staleness / CheckIsSourceOnly / Confirmation / GateEnforcesConfirmation tested the
# s2_run1 / s2_run2 modules of the combined plan, retired 2026-12-14 (s2_run2_lists.py replaces it).

if __name__ == "__main__":
    unittest.main()
