"""S2 fresh-pair list builder and module.

The dry run cannot catch a job the planner never sees: s1_config.py builds one GPU lane per entry of
the module's LANES, reads only LANE_JOBS[:len(LANES)], and anything past that is dropped in silence
while the planner still reports "check: OK". These tests assert the module's own shape instead.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO]
import s2_lists  # noqa: E402


class Module(unittest.TestCase):
    def setUp(self):
        import s2_freshpair_split_order as m
        self.m = m

    def test_every_job_is_scheduled(self):
        """The 2026-12-14 bug: LANES had one entry, LANE_JOBS four, so 60 of 89 configs and 4 of the
        6 pairs were dropped without a word and the dry run still passed."""
        m = self.m
        dropped = m.LANE_JOBS[len(m.LANES):]
        lost = [(mo, p) for lane in dropped for mo, p in lane]
        self.assertEqual(lost, [], f"jobs past LANE_JOBS[{len(m.LANES)}] are never scheduled: {lost}")

    def test_all_six_pairs_reach_a_lane(self):
        m = self.m
        scheduled = {p for lane in m.LANE_JOBS[:len(m.LANES)] for _, p in lane}
        self.assertEqual(scheduled, set(s2_lists.PAIRS))

    def test_config_count_survives_scheduling(self):
        m = self.m
        n = sum(len(m.ALL[mo][p]) for lane in m.LANE_JOBS[:len(m.LANES)] for mo, p in lane)
        self.assertEqual(n, sum(len(v) for v in m.ALL[s2_lists.MODEL].values()))

    def test_qwen_stays_on_gpu_2(self):
        """SCORING.md's frozen v1 picks for Qwen are GPU 2's; (24,8) differs by GPU, so another lane
        would score the sealed pick against a split the protocol does not name."""
        m = self.m
        for gpu, lane in enumerate(m.LANE_JOBS):
            if gpu != 2:
                self.assertEqual(lane, [], f"GPU {gpu} carries fresh pairs; they are pre-registered on GPU 2")
        self.assertEqual(len(m.LANE_JOBS[2]), len(s2_lists.PAIRS))

    def test_lanes_has_one_entry_per_gpu(self):
        self.assertEqual(len(self.m.LANES), 4)

    def test_every_split_fits_and_sums(self):
        import memory_limits as ml
        mm = ml.MemoryModel(ml.REFERENCE_SHAPES[s2_lists.MODEL], s2_lists.SEQ_LEN, s2_lists.MAX_NEW)
        for (b, mb), splits in self.m.ALL[s2_lists.MODEL].items():
            for s in splits:
                self.assertTrue(s2_lists.fits(tuple(s), b, mb, mm), f"{s} at ({b},{mb})")


class Picks(unittest.TestCase):
    def run_builder(self, picks):
        with tempfile.TemporaryDirectory() as d:
            pj, out = os.path.join(d, "p.json"), os.path.join(d, "mod.py")
            json.dump(picks, open(pj, "w"))
            p = subprocess.run([sys.executable, os.path.join(REPO, "s2_lists.py"),
                                "--picks", pj, "--out", out],
                               capture_output=True, text=True, cwd=REPO)
            return p.stdout + p.stderr, os.path.exists(out)

    def test_empty_picks_are_refused(self):
        """An empty dict used to build v1's own list and look like a success (review 2026-12-14)."""
        out, wrote = self.run_builder({"control1": {}, "control2": {}, "v11": {}})
        self.assertIn("incomplete", out)
        self.assertFalse(wrote, "a module was written from picks that measure fewer versions")

    def test_partial_picks_are_refused(self):
        picks = {v: {"24,8": [33, 10, 4, 1]} for v in ("control1", "control2", "v11")}
        out, wrote = self.run_builder(picks)
        self.assertIn("missing 15 of 18", out)
        self.assertFalse(wrote)

    def full(self):
        """A plausible post-probe picks file: the three versions differ from each other and from v1,
        and every split fits at every pair."""
        return {"control1": {f"{b},{mb}": [33, 10, 4, 1] for b, mb in s2_lists.PAIRS},
                "control2": {f"{b},{mb}": [40, 5, 2, 1] for b, mb in s2_lists.PAIRS},
                "v11": {f"{b},{mb}": [25, 14, 6, 3] for b, mb in s2_lists.PAIRS}}

    def test_infeasible_pick_is_refused(self):
        full = self.full()
        full["v11"]["24,2"] = [46, 1, 1, 0]  # rank 3 empty: never feasible
        out, wrote = self.run_builder(full)
        self.assertIn("do not fit", out)
        self.assertFalse(wrote)

    def test_complete_picks_build(self):
        out, wrote = self.run_builder(self.full())
        self.assertTrue(wrote, out)
        self.assertIn("configs over 6 pairs", out)

    def test_every_version_pick_is_measured_at_every_pair(self):
        """Each version's pick must appear in its pair's list -- de-duplicated when two versions agree,
        but never absent."""
        full = self.full()
        with tempfile.TemporaryDirectory() as d:
            pj, out = os.path.join(d, "p.json"), os.path.join(d, "mod.py")
            with open(pj, "w") as fh:
                json.dump(full, fh)
            subprocess.run([sys.executable, os.path.join(REPO, "s2_lists.py"), "--picks", pj, "--out", out],
                           capture_output=True, text=True, cwd=REPO, check=True)
            ns = {}
            exec(open(out).read(), ns)
            for b, mb in s2_lists.PAIRS:
                splits = [list(x) for x in ns["ALL"][s2_lists.MODEL][(b, mb)]]
                for v in ("control1", "control2", "v11"):
                    self.assertIn(full[v][f"{b},{mb}"], splits, f"{v} pick missing at ({b},{mb})")
                self.assertIn(list(s2_lists.V1[(b, mb)]), splits, f"v1 pick missing at ({b},{mb})")


if __name__ == "__main__":
    unittest.main()
