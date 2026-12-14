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


class Modules(unittest.TestCase):
    """The two generated modules against the sources they were built from."""

    def setUp(self):
        self.r1 = importlib.import_module("s2_run1_split_order")
        self.r2 = importlib.import_module("s2_run2_split_order")
        self.fresh = importlib.import_module("s2_freshpair_split_order")
        self.stagec = importlib.import_module("s1_stageC_split_order")

    def test_one_lane_entry_per_gpu(self):
        """s1_config builds one lane per LANES entry and reads only LANE_JOBS[:len(LANES)]."""
        for m in (self.r1, self.r2):
            self.assertEqual(len(m.LANES), 4)
            self.assertEqual([j for lane in m.LANE_JOBS[len(m.LANES):] for j in lane], [])

    def test_every_lane_name_has_splits(self):
        """s_study.sh asserts all(ALL[k] for k in LANES) before touching anything; an idle lane
        naming a model with no splits killed the stage with a bare KeyError (2026-12-14)."""
        for m in (self.r1, self.r2):
            for name in m.LANES:
                self.assertTrue(m.ALL.get(name), f"LANES names {name!r} but ALL has no splits")

    def test_every_lane_has_work_in_run_1(self):
        """An idle lane in run 1 is the waste this whole design exists to remove."""
        self.assertTrue(all(self.r1.LANE_JOBS), "a GPU sits idle during run 1")

    def test_fresh_pairs_are_in_run_1_on_gpu_2_only(self):
        """SCORING.md's sealed v1 picks for Qwen are GPU 2's, and at (24,8) the pick differs by
        GPU, so a fresh pair elsewhere would be scored against a split the protocol does not name."""
        fresh_pairs = {p for lane in self.fresh.LANE_JOBS for _, p in lane}
        self.assertEqual({p for _, p in self.r1.LANE_JOBS[sl.FRESH_GPU]}, fresh_pairs)
        for gpu, lane in enumerate(self.r1.LANE_JOBS):
            if gpu != sl.FRESH_GPU:
                self.assertEqual({p for _, p in lane} & fresh_pairs, set())
        # Run 2 may hold the same (model, pair) keys on GPU 2 -- those are the CONFIRMATION, a
        # second measurement of run 1's splits, not the fresh-pair list run again.
        conf = self.confirm_pairs()
        for gpu, lane in enumerate(self.r2.LANE_JOBS):
            repeated = {p for _, p in lane} & fresh_pairs
            if gpu == sl.FRESH_GPU:
                self.assertEqual(repeated - conf, set(),
                                 "a fresh pair is in run 2 but is not the confirmation")
            else:
                self.assertEqual(repeated, set(), "a fresh pair is scheduled off GPU 2")

    def test_stage_c_pairs_keep_their_s1_gpu(self):
        """Stage C is the second measurement of an S1 split; on another card it is not a repeat."""
        for gpu in range(4):
            here = [mp for m in (self.r1, self.r2) for mp in m.LANE_JOBS[gpu]
                    if mp in self.stagec.LANE_JOBS[gpu] or True]
            for model, pair in here:
                if gpu == sl.FRESH_GPU and (model, pair) not in self.stagec.LANE_JOBS[gpu]:
                    continue  # the fresh pairs, which are not stage C
                self.assertIn((model, pair), self.stagec.LANE_JOBS[gpu],
                              f"{model} {pair} runs on GPU {gpu}, not its S1 GPU")

    def test_all_of_stage_c_runs_exactly_once(self):
        want = {(gpu, m, p) for gpu, lane in enumerate(self.stagec.LANE_JOBS) for m, p in lane}
        conf = self.confirm()
        conf_pairs = self.confirm_pairs()
        got = []
        for mod in (self.r1, self.r2):
            for gpu, lane in enumerate(mod.LANE_JOBS):
                for m, p in lane:
                    if gpu == sl.FRESH_GPU and p in conf_pairs and conf \
                            and mod.ALL[m][p] == list(conf.ALL[m][p]):
                        continue  # a confirmation job, not stage C
                    if (gpu, m, p) in want:
                        got.append((gpu, m, p))
        self.assertEqual(sorted(got), sorted(want), "a stage C pair is missing or doubled")
        self.assertEqual(len(got), len(set(got)))

    def confirm_pairs(self):
        c = self.confirm()
        return {p for lane in c.LANE_JOBS for _, p in lane} if c else set()

    @staticmethod
    def confirm():
        try:
            return importlib.import_module("s2_confirm_split_order")
        except ImportError:  # built on the box from run 1's results
            return None

    def test_splits_match_the_source_modules(self):
        conf = self.confirm()
        conf_pairs = self.confirm_pairs()
        for mod, is_run1 in ((self.r1, True), (self.r2, False)):
            for gpu, lane in enumerate(mod.LANE_JOBS):
                for model, pair in lane:
                    if is_run1 and gpu == sl.FRESH_GPU:
                        src = self.fresh
                    elif not is_run1 and gpu == sl.FRESH_GPU and pair in conf_pairs \
                            and mod.ALL[model][pair] == list(conf.ALL[model][pair]):
                        src = conf  # the confirmation's own list, not stage C's
                    else:
                        src = self.stagec
                    self.assertEqual(mod.ALL[model][pair], list(src.ALL[model][pair]),
                                     f"{model} {pair} differs from its source module")

    def test_the_launcher_knows_both_stages(self):
        """The argument parser and the stage->module case are separate lists in s_study.sh; a stage
        in one and not the other dies with "unknown argument" on leased GPU time (2026-12-14)."""
        sh = open(os.path.join(REPO, "s_study.sh")).read()
        listed = [x.strip() for x in re.search(r"name a stage: ([^\"]+)", sh).group(1).split("|")]
        for stage in ("run1", "run2"):
            self.assertIn(stage, listed)
            self.assertIn(f'{stage}) MODULE="s2_{stage}_split_order"', sh)

    def test_the_launcher_gates_both_stages_on_freshness(self):
        """A rebuilt fresh-pair list must not be able to reach the GPUs through a stale module."""
        sh = open(os.path.join(REPO, "s_study.sh")).read()
        self.assertRegex(sh, r'STAGE" = run1 \].*\|\|.*STAGE" = run2')
        self.assertIn("s2_combined_lists.py --check", sh)


class Staleness(unittest.TestCase):
    """The snapshot problem: rebuilding the fresh-pair list after the probe leaves the run modules
    carrying the pre-probe list, and every other check passes because they are self-consistent."""

    def test_a_changed_split_list_is_detected(self):
        import tempfile
        want_jobs = [[("qwen_14b", (24, 8))]]
        want = {"qwen_14b": {(24, 8): [[1, 1, 1, 1], [2, 1, 1, 0]]}}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.py")
            sl.write_module({"qwen_14b": {(24, 8): [[1, 1, 1, 1]]}}, want_jobs, ["qwen_14b"], path,
                            [(0, "fresh pairs", want_jobs[0], 1)])
            problems = sl.stale_against(path, want, want_jobs)
        self.assertTrue(problems)
        self.assertIn("1 splits here, 2 in the source module", problems[0])

    def test_a_matching_module_is_accepted(self):
        import tempfile
        want_jobs = [[("qwen_14b", (24, 8))]]
        want = {"qwen_14b": {(24, 8): [[1, 1, 1, 1]]}}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.py")
            sl.write_module(want, want_jobs, ["qwen_14b"], path, [(0, "fresh pairs", want_jobs[0], 1)])
            self.assertEqual(sl.stale_against(path, want, want_jobs), [])

    def test_a_missing_module_is_detected(self):
        self.assertTrue(sl.stale_against("/nonexistent/m.py", {}, []))

    def test_the_modules_on_disk_are_current(self):
        """Guards the repo itself: a committed run module that no longer matches its sources."""
        import subprocess
        p = subprocess.run([sys.executable, os.path.join(REPO, "s2_combined_lists.py"), "--check"],
                           capture_output=True, text=True, timeout=300, cwd=REPO)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main()


class CheckIsSourceOnly(unittest.TestCase):
    """--check runs on the BOX as s_study.sh's pre-launch gate. It must answer from the modules and
    their sources alone: how the work was divided between the runs is a Mac decision already baked
    into the modules, and recomputing it on the box would need the S1 exports shipped there for
    nothing (review 2026-12-14 -- main() called read_medians() before testing a.check)."""

    def test_check_does_not_read_the_s1_exports(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, HOME=tmp)  # no ~/Desktop/AP/logs under here
            p = subprocess.run([sys.executable, os.path.join(REPO, "s2_combined_lists.py"),
                                "--check", "--runs", os.path.join(tmp, "nope")],
                               capture_output=True, text=True, timeout=300, cwd=REPO, env=env)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("no S1 result CSVs", p.stdout + p.stderr)

    def test_check_still_catches_a_rebuilt_fresh_list(self):
        """The case the gate exists for: s2_lists.py --picks rebuilds the fresh-pair list after the
        probe and the run modules keep the pre-probe list, self-consistently."""
        fresh = importlib.import_module("s2_freshpair_split_order")
        stagec = importlib.import_module("s1_stageC_split_order")
        grown = types.ModuleType("grown")
        grown.LANES, grown.LANE_JOBS = fresh.LANES, fresh.LANE_JOBS
        grown.ALL = {m: {p: list(v) + [[1, 1, 1, 45]] for p, v in d.items()}
                     for m, d in fresh.ALL.items()}
        problems = sl.check_against_sources(os.path.join(REPO, "s2_run1_split_order.py"),
                                            os.path.join(REPO, "s2_run2_split_order.py"),
                                            grown, stagec, Modules.confirm())
        self.assertTrue(problems, "a grown fresh-pair list was not detected")
        self.assertTrue(any("splits here" in w for w in problems))


class Confirmation(unittest.TestCase):
    """Run 2 budgeted CONFIRM_H for the confirmation and carried none of its jobs: the stage would
    have run GPU 2's stage C and silently skipped the second measurement the pre-registration
    requires, with the freshness gate passing (review 2026-12-14)."""

    def setUp(self):
        self.conf = Modules.confirm()
        if self.conf is None:
            self.skipTest("no confirmation module; it is built on the box from run 1's results")
        self.r2 = importlib.import_module("s2_run2_split_order")

    def test_run_2_carries_every_confirmation_pair(self):
        want = [(m, tuple(p)) for lane in self.conf.LANE_JOBS for m, p in lane]
        lane = [(m, tuple(p)) for m, p in self.r2.LANE_JOBS[sl.FRESH_GPU]]
        for key in want:
            self.assertIn(key, lane, f"confirmation pair {key} is in no run-2 lane")

    def test_the_confirmation_runs_first_in_the_lane(self):
        """--stop-at cuts the tail. The confirmation is the one result of this lease that cannot be
        re-run later, so stage C must be what gets cut, not it."""
        want = [(m, tuple(p)) for lane in self.conf.LANE_JOBS for m, p in lane]
        lane = [(m, tuple(p)) for m, p in self.r2.LANE_JOBS[sl.FRESH_GPU]]
        self.assertEqual(lane[:len(want)], want)

    def test_the_confirmations_own_splits_are_used(self):
        for lane in self.conf.LANE_JOBS:
            for model, pair in lane:
                self.assertEqual(self.r2.ALL[model][pair], list(self.conf.ALL[model][pair]),
                                 f"{model} {pair} in run 2 is not the confirmation's list")

    def test_a_confirmation_off_gpu_2_is_refused(self):
        """A second measurement on another card is not a repeat of the first."""
        bad = types.ModuleType("bad")
        bad.LANES = ["qwen_14b"] * 4
        bad.LANE_JOBS = [[("qwen_14b", (24, 8))], [], [], []]
        bad.ALL = {"qwen_14b": {(24, 8): [[33, 10, 4, 1]]}}
        with self.assertRaises(SystemExit) as e:
            sl.add_confirmation({}, [[], [], [], []], [(g, "", [], 0) for g in range(4)], bad)
        self.assertIn("not a repeat", str(e.exception))

    def test_an_empty_confirmation_is_refused(self):
        empty = types.ModuleType("empty")
        empty.LANES = ["qwen_14b"] * 4
        empty.LANE_JOBS = [[], [], [], []]
        empty.ALL = {"qwen_14b": {}}
        with self.assertRaises(SystemExit) as e:
            sl.add_confirmation({}, [[], [], [], []], [(g, "", [], 0) for g in range(4)], empty)
        self.assertIn("schedules nothing", str(e.exception))

    def test_the_builder_looks_for_run_1s_export_name(self):
        """s_study.sh records every stage as "s1_<stage>", so run 1's results land in s1_run1/.
        This went wrong twice: first hardcoded as s2_freshpair, then left behind when the stage was
        renamed from combined to run1."""
        import s2_confirm_lists
        self.assertEqual(s2_confirm_lists.STAGES[0], "s1_run1")


class GateEnforcesConfirmation(unittest.TestCase):
    """The gate checked that every fresh-pair and stage C job was present, which passes both ways
    of losing the confirmation: never rebuilding run 2 with --confirm, and rebuilding from a short
    list. Run 2 is the last chance to take the second measurement (review 2026-12-14)."""

    def setUp(self):
        self.fresh = importlib.import_module("s2_freshpair_split_order")
        self.stagec = importlib.import_module("s1_stageC_split_order")
        self.r1 = os.path.join(REPO, "s2_run1_split_order.py")
        self.r2 = os.path.join(REPO, "s2_run2_split_order.py")

    def a_confirmation(self, pairs):
        m = types.ModuleType("conf")
        m.LANES = ["qwen_14b"] * 4
        m.LANE_JOBS = [[], [], [("qwen_14b", p) for p in pairs], []]
        m.ALL = {"qwen_14b": {p: [[30, 10, 4, 4]] for p in pairs}}
        return m

    def test_run_2_without_confirmation_jobs_is_refused(self):
        """The committed run 2 has none yet -- it is built with --confirm on the box."""
        conf = self.a_confirmation([p for _, p in self.fresh.LANE_JOBS[sl.FRESH_GPU]])
        problems = sl.check_against_sources(self.r1, self.r2, self.fresh, self.stagec, conf)
        self.assertTrue(problems, "run 2 passed the gate with no confirmation jobs")
        self.assertTrue(any("is missing; rebuild with --confirm" in w for w in problems))

    def test_no_confirmation_module_leaves_the_gate_quiet(self):
        """Before run 1 there is no confirmation to carry, so the gate must not block run 1."""
        self.assertEqual(sl.check_against_sources(self.r1, self.r2, self.fresh, self.stagec, None), [])

    def test_a_confirmation_off_gpu_2_is_refused(self):
        m = self.a_confirmation([(24, 8)])
        m.LANE_JOBS = [[("qwen_14b", (24, 8))], [], [], []]
        problems = sl.check_against_sources(self.r1, self.r2, self.fresh, self.stagec, m)
        self.assertTrue(any("ran on GPU 2" in w for w in problems))
