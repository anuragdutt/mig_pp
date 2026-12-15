"""s2_run2_lists.py: run 2's three parts, the S1-gap spill to idle lanes, and a full build from a fake
run-1 export (skipped without the S2 launch export, the S1 exports or PuLP).

    PYTHONPATH=<pulplib>:tests .venv/bin/python -m unittest test_s2_run2
"""
import csv
import glob
import importlib
import json
import os
import statistics
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO]
import s2_fresh24_split_order as run1  # noqa: E402
import s2_lists  # noqa: E402

try:  # s2_run2_lists -> graph_placement imports PuLP at the top
    import s2_run2_lists as r2  # noqa: E402
except ImportError as e:
    raise unittest.SkipTest(f"needs PuLP (PYTHONPATH=<pulplib>): {e}")

W = (1.0, 1.9, 3.6, 3.6)  # a synthetic latency with one valley: slowest weighted rank


def fake_ms(split):
    return 1000 * max(x * w for x, w in zip(split, W)) + 10 * sum(split)


def fake_measured(fail_last=True):
    """read_run's shape for every run-1 pair: every split ok except the last one."""
    out = {}
    for model, pairs in run1.ALL.items():
        for pair, splits in pairs.items():
            keep = splits[:-1] if fail_last else splits
            out[(model, pair)] = {"splits": {tuple(s): [fake_ms(s)] for s in keep}, "sec": 200.0}
    return out


def write_fake_export(root):
    run = os.path.join(root, "runs", "20261214_190000")
    for g, lane in enumerate(run1.LANE_JOBS):
        for i, (m, p) in enumerate(lane):
            d = os.path.join(run, f"gpu{g}", f"{i + 1:02d}_{m}")
            os.makedirs(d)
            with open(os.path.join(d, "job.json"), "w") as f:
                json.dump({"model_key": m, "batch_mb_pairs": [list(p)]}, f)
            splits = run1.ALL[m][p]
            with open(os.path.join(d, "mig_benchmark_results.csv"), "w") as f:
                w = csv.writer(f)
                w.writerow(["split", "batch_size", "microbatch_size", "total_latency_ms", "status"])
                for j, s in enumerate(splits):
                    w.writerow([json.dumps(s), p[0], p[1], f"{fake_ms(s):.1f}",
                                "error" if j == len(splits) - 1 else "ok"])
            for name, v in (("started_at", 1000), ("finished_at", 1000 + 200 * len(splits))):
                with open(os.path.join(d, name), "w") as f:
                    f.write(str(v))


class Confirm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measured = fake_measured()
        cls.part = r2.confirm_part(cls.measured)

    def test_every_pick_of_every_pair_runs_again(self):
        for model, pairs in run1.PICKS.items():
            for pair, picks in pairs.items():
                for name in r2.NAMES:
                    self.assertIn(tuple(picks[name]), self.part[(model, pair)], (model, pair, name))

    def test_the_3pct_group_runs_again(self):
        for key, e in self.measured.items():
            med = {s: statistics.median(v) for s, v in e["splits"].items()}
            best = min(med.values())
            for s, v in med.items():
                if v <= best * 1.03:
                    self.assertIn(s, self.part[key], key)

    def test_a_split_without_an_ok_row_is_measured_again(self):
        for (model, pair) in self.measured:
            self.assertIn(tuple(run1.ALL[model][pair][-1]), self.part[(model, pair)])

    def test_a_pair_run_1_never_reached_gets_its_whole_list(self):
        measured = dict(self.measured)
        key = next(iter(measured))
        del measured[key]
        part = r2.confirm_part(measured)
        for s in run1.ALL[key[0]][key[1]]:
            self.assertIn(tuple(s), part[key])

    def test_mistral_24_2_gets_a_first_run_with_every_picks_neighbourhood(self):
        lst = self.part[r2.FIRST]
        picks = run1.PICKS["mistral_24b"][(24, 2)]
        fits = r2.fits_for("mistral_24b")
        for name in r2.NAMES:
            self.assertIn(tuple(picks[name]), lst)
        for name in ("v1", "v11", "v12"):
            for s in s2_lists.neighbours(picks[name]):
                if fits(s, (24, 2)):
                    self.assertIn(tuple(s), lst, name)

    def test_no_duplicates(self):
        for key, lst in self.part.items():
            self.assertEqual(len(lst), len(set(lst)), key)


class Moves(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measured = fake_measured()
        cls.confirm = r2.confirm_part(cls.measured)
        cls.part = r2.moves_part(cls.measured, cls.confirm)

    def test_nothing_run_1_listed_or_confirm_holds(self):
        for (model, pair), lst in self.part.items():
            have = {tuple(s) for s in run1.ALL.get(model, {}).get(pair, [])} | set(self.confirm[(model, pair)])
            self.assertFalse(have & set(lst), (model, pair))

    def test_the_picks_and_the_best_have_their_neighbourhood_covered(self):
        for (model, pair), e in self.measured.items():
            fits = r2.fits_for(model)
            best = min(e["splits"], key=lambda s: statistics.median(e["splits"][s]))
            covered = ({tuple(s) for s in run1.ALL[model][pair]} | set(self.confirm[(model, pair)])
                       | set(self.part.get((model, pair), [])))
            for src in (best, run1.PICKS[model][pair]["v12"], run1.PICKS[model][pair]["v11"]):
                for s in s2_lists.neighbours(src):
                    if fits(s, pair):
                        self.assertIn(tuple(s), covered, (model, pair, src))

    def test_every_split_fits(self):
        for (model, pair), lst in self.part.items():
            fits = r2.fits_for(model)
            self.assertTrue(all(fits(s, pair) for s in lst), (model, pair))


class Spill(unittest.TestCase):
    def test_a_job_within_budget_stays_home(self):
        self.assertEqual(r2.spill([1.0, 1.0], 10)([(0, 2.0, 2.5)]), [0])

    def test_a_job_past_budget_moves_to_the_lane_that_ends_first(self):
        self.assertEqual(r2.spill([9.0, 1.0, 3.0], 10)([(0, 2.0, 2.5)]), [1])

    def test_no_move_when_the_other_lane_would_not_end_earlier(self):
        self.assertEqual(r2.spill([9.0, 9.0], 10)([(0, 2.0, 2.5)]), [0])

    def test_placement_accumulates(self):
        # lane 0 full; two jobs: first goes to lane 1, second sees lane 1 busier and returns home
        self.assertEqual(r2.spill([9.0, 8.0], 10)([(0, 2.0, 2.5), (0, 2.0, 2.5)]), [1, 0])


class Build(unittest.TestCase):
    """The whole builder on a fake run-1 export, then the module it writes."""

    @classmethod
    def setUpClass(cls):
        need = [os.path.expanduser("~/Desktop/AP/logs/s2_launch/runs"), os.path.expanduser("~/Desktop/AP/logs/s1_stageA")]
        if not all(os.path.isdir(p) for p in need):
            raise unittest.SkipTest("no S2 launch export or S1 exports on this machine")
        try:
            import pulp  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("no PuLP (PYTHONPATH=<pulplib>)")
        cls.tmp = tempfile.TemporaryDirectory()
        write_fake_export(os.path.join(cls.tmp.name, "fresh"))
        cls.mods = {}
        for name, budget in (("normal", 12.75), ("tight", 7.0)):
            out = os.path.join(cls.tmp.name, f"run2_{name}.py")
            r2.main(fresh24=os.path.join(cls.tmp.name, "fresh"), out=out, budget_h=budget)
            spec = importlib.util.spec_from_file_location(f"run2_{name}", out)
            cls.mods[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.mods[name])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_job_has_its_splits_and_every_lane_name_has_splits(self):
        for m in self.mods.values():
            self.assertEqual(len(m.LANE_JOBS), 4)
            for lane in m.LANE_JOBS:
                for model, pair, part in lane:
                    self.assertTrue(m.PARTS[part][model][pair])
            self.assertTrue(all(m.ALL[k] for k in m.LANES))

    def test_parts_run_in_priority_order_in_every_lane(self):
        for m in self.mods.values():
            for lane in m.LANE_JOBS:
                ranks = [r2.PARTS_ORDER.index(p) for _, _, p in lane]
                self.assertEqual(ranks, sorted(ranks))

    def test_mistral_24_2_is_gpu_0s_first_job(self):
        for m in self.mods.values():
            self.assertEqual(m.LANE_JOBS[0][0], ("mistral_24b", (24, 2), "confirm"))

    def test_fresh_pairs_stay_on_their_run_1_gpu(self):
        for m in self.mods.values():
            for g, lane in enumerate(m.LANE_JOBS):
                for model, pair, part in lane:
                    if part in ("confirm", "moves"):
                        self.assertEqual(g, r2.fresh_gpu(model, pair), (model, pair, part))

    def test_s1_repeats_are_second_runs_on_s1s_gpu(self):
        import s1_stageC_lists as stc
        data, where, _ = stc.read_s1(os.path.expanduser("~/Desktop/AP/logs"))
        n = 0
        for m in self.mods.values():
            for g, lane in enumerate(m.LANE_JOBS):
                for model, pair, part in lane:
                    if part != "s1rep":
                        continue
                    n += 1
                    self.assertEqual(g, where[model][pair], (model, pair))  # never moved
                    runs = {tuple(stc.parse_split(s)): len(v) for s, v in data[model][pair].items()}
                    for s in m.PARTS[part][model][pair]:
                        self.assertLess(runs[tuple(s)], 2, (model, pair, s))  # measured once, not unmeasured
            self.assertEqual(m.LANE_JOBS[0][0][2], "confirm")
        self.assertGreater(n, 0)

    def test_a_moved_s1_pair_starts_with_its_s1_best_as_anchor(self):
        import s1_stageC_lists as stc
        data, where, _ = stc.read_s1(os.path.expanduser("~/Desktop/AP/logs"))
        moved = 0
        for m in self.mods.values():
            for g, lane in enumerate(m.LANE_JOBS):
                for model, pair, part in lane:
                    if part != "s1gap":
                        continue
                    med = {tuple(stc.parse_split(s)): statistics.median(v) for s, v in data[model][pair].items()}
                    lst = [tuple(s) for s in m.PARTS[part][model][pair]]
                    if g != where[model][pair]:
                        moved += 1
                        self.assertEqual(lst[0], min(med, key=med.get))
                        self.assertFalse(set(lst[1:]) & set(med))
                    else:
                        self.assertFalse(set(lst) & set(med), (model, pair))  # only S1's gaps
        self.assertGreater(moved, 0, "the tight budget moved nothing: the spill was not exercised")

    def test_v12s_never_run_s1_picks_are_in(self):
        for m in self.mods.values():
            for model, pair in (("qwen_14b", (8, 4)), ("qwen_14b", (16, 8)), ("qwen_14b", (64, 32)),
                                ("mistral_24b", (16, 8)), ("mistral_24b", (32, 16))):
                self.assertIn(m.S1_V12[model][pair], m.PARTS["s1gap"][model][pair])

    def test_lane_names_are_the_home_models_and_run1_is_recorded(self):
        for m in self.mods.values():
            self.assertEqual(m.LANES, ["vicuna_13b", "llama_13b", "qwen_14b", "mistral_24b"])
            self.assertEqual(m.BUILT_BY, "s2_run2_lists.py")
            self.assertEqual(m.RUN1, "20261214_190000")

    def test_picks_are_run_1s(self):
        for m in self.mods.values():
            self.assertEqual(m.PICKS, run1.PICKS)


class NoExportWritesNothing(unittest.TestCase):
    def test_preview_only(self):
        if not os.path.isdir(os.path.expanduser("~/Desktop/AP/logs/s2_launch/runs")):
            self.skipTest("no S2 launch export")
        try:
            import pulp  # noqa: F401
        except ImportError:
            self.skipTest("no PuLP")
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "m.py")
            r2.main(fresh24=os.path.join(tmp, "none"), out=out)
            self.assertFalse(glob.glob(out))


class Launcher(unittest.TestCase):
    def test_run2_refuses_a_stale_or_foreign_module(self):
        sh = open(os.path.join(REPO, "s_study.sh")).read()
        self.assertIn('BUILT_BY", None) == "s2_run2_lists.py"', sh)
        self.assertIn('m.RUN1 == os.path.basename(runs[-1]', sh)

    def test_run2_maps_to_the_new_module_and_run1_is_gone(self):
        sh = open(os.path.join(REPO, "s_study.sh")).read()
        self.assertIn('run2) MODULE="s2_run2_split_order"', sh)
        self.assertNotIn("run1)", sh)
        self.assertNotIn("s2_combined_lists.py --check", sh)


if __name__ == "__main__":
    unittest.main()
