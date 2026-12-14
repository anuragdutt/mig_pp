"""S2 pick generator (s2_picks.py) and fresh-pair confirmation builder (s2_confirm_lists.py).

Neither can be exercised against real S2 data before the lease, so these tests drive both on a
synthetic probe set and a synthetic first-run export. What they protect is the part that does not
depend on the numbers: that control 1 and control 2 differ only by the divisor, that v1.1 sees the
added gap points, that a probe predating the 2026-12-13 count fix is refused instead of silently
producing controls that are not controls, and that every version's pick reaches the confirmation
list whether or not it lands in the 3% group.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "mig_pp", "milp")]
import s2_confirm_lists as sc  # noqa: E402
import s2_lists  # noqa: E402

try:  # s2_picks imports graph_placement, which needs PuLP; the gap logic below does not solve
    import s2_picks  # noqa: E402
except ImportError as e:  # pragma: no cover
    s2_picks = None
    _why = f"s2_picks needs PuLP: {e}"

GAP_MB = (1, 2, 4, 8, 16, 32)
# A pair with no V1_GPU_VARIANT: (24,8) has one, and its variant is a pick in its own right, so
# using it would make every fixture carry an extra unmeasured pick.
PLAIN_PAIR = next(p for p in s2_lists.PAIRS if p not in s2_lists.V1_GPU_VARIANT)
LAYERS = 8


def gap_row(mb, kernels, kernels_all):
    """One boundary_gap entry shaped as measure_common.boundary_gap records it."""
    kernel_us = 1000.0 + mb
    span = kernel_us + 500.0 + 10 * mb  # some idle on top of the kernel sum
    r = dict(kernels=float(kernels), kernels_all=float(kernels_all), kernel_us=kernel_us,
             span_queued_us=span, span_live_us=span + 50.0, launch_live_us=20.0,
             kernel_names={"flash_fwd_kernel": LAYERS})
    for mode in ("queued", "live"):
        r[f"gap_{mode}_us_per_kernel"] = (r[f"span_{mode}_us"] - kernel_us) / r["kernels"]
    return r


def fake_set(with_kernels_all=True, mbs=GAP_MB):
    """A constants set with the few fields regap() touches, one entry per slice."""
    slices = {}
    for gb in (40, 20, 10):
        by_mb = {}
        for mb in mbs:
            r = gap_row(mb, 40 * LAYERS, 46 * LAYERS)
            if not with_kernels_all:
                del r["kernels_all"]
            by_mb[str(mb)] = r
        slices[gb] = {"boundary_gap": by_mb, "boundary_gap_layers": LAYERS}
    return {"slices": slices, "source": "fake"}


@unittest.skipIf(s2_picks is None, "PuLP not installed")
class Regap(unittest.TestCase):
    def test_control1_uses_the_old_divisor(self):
        """control 1 must reproduce the pre-fix convention: the span divided by the count INCLUDING
        Memcpy/Memset. If it quietly used the compute count it would be identical to control 2 and
        the divisor fix would have nothing to isolate it against."""
        out = s2_picks.regap(fake_set(), "kernels_all", s2_picks.V1_GAP_MB)
        r = out["slices"][40]["boundary_gap"]["8"]
        src = gap_row(8, 40 * LAYERS, 46 * LAYERS)
        self.assertAlmostEqual(r["gap_live_us_per_kernel"],
                               (src["span_live_us"] - src["kernel_us"]) / (46 * LAYERS))

    def test_control2_uses_the_compute_divisor(self):
        out = s2_picks.regap(fake_set(), "kernels", s2_picks.V1_GAP_MB)
        r = out["slices"][40]["boundary_gap"]["8"]
        src = gap_row(8, 40 * LAYERS, 46 * LAYERS)
        self.assertAlmostEqual(r["gap_live_us_per_kernel"],
                               (src["span_live_us"] - src["kernel_us"]) / (40 * LAYERS))

    def test_the_two_controls_differ_only_by_the_divisor(self):
        a = s2_picks.regap(fake_set(), "kernels_all", s2_picks.V1_GAP_MB)["slices"][40]["boundary_gap"]
        b = s2_picks.regap(fake_set(), "kernels", s2_picks.V1_GAP_MB)["slices"][40]["boundary_gap"]
        self.assertEqual(set(a), set(b))
        for mb in a:
            self.assertAlmostEqual(a[mb]["gap_live_us_per_kernel"] * 46,
                                   b[mb]["gap_live_us_per_kernel"] * 40)

    def test_controls_see_only_v1s_three_gap_points(self):
        """The whole point of control 2 -> v1.1 is the added points. A control that kept all six
        would make that comparison measure nothing."""
        for divisor in ("kernels_all", "kernels"):
            got = s2_picks.regap(fake_set(), divisor, s2_picks.V1_GAP_MB)["slices"][40]["boundary_gap"]
            self.assertEqual(sorted(int(m) for m in got), [1, 8, 32])

    def test_v11_sees_every_measured_point(self):
        got = s2_picks.regap(fake_set(), "kernels", None)["slices"][40]["boundary_gap"]
        self.assertEqual(sorted(int(m) for m in got), list(GAP_MB))

    def test_a_probe_without_kernels_all_is_refused(self):
        """S1's own probe sets predate the count fix. Deriving "control 1" from one would divide by
        a count that is not there, or silently fall back -- either way it would not be v1's
        convention, and the control would be a different version wearing its name."""
        with self.assertRaises(SystemExit) as e:
            s2_picks.regap(fake_set(with_kernels_all=False), "kernels_all", s2_picks.V1_GAP_MB)
        self.assertIn("kernels_all", str(e.exception))

    def test_a_missing_gap_point_is_refused(self):
        """A set measured at 1, 8, 32 cannot produce v1.1: interpolating the missing points is
        exactly what v1 did and what v1.1 exists to stop."""
        with self.assertRaises(SystemExit) as e:
            s2_picks.regap(fake_set(mbs=(1, 8, 32)), "kernels", GAP_MB)
        self.assertIn("missing gap points", str(e.exception))

    def test_version_table_matches_the_sealed_pre_registration(self):
        self.assertEqual(s2_picks.VERSIONS["control1"], ("kernels_all", s2_picks.V1_GAP_MB))
        self.assertEqual(s2_picks.VERSIONS["control2"], ("kernels", s2_picks.V1_GAP_MB))
        self.assertEqual(s2_picks.VERSIONS["v11"], ("kernels", None))
        self.assertEqual(s2_picks.V1_GAP_MB, (1, 8, 32))


@unittest.skipIf(s2_picks is None, "PuLP not installed")
class PicksCheck(unittest.TestCase):
    def test_a_pick_outside_the_space_is_refused(self):
        bad = {"v11": {f"{b},{mb}": [48, 0, 0, 0] for b, mb in s2_lists.PAIRS}}
        self.assertTrue(s2_picks.check(bad, s2_lists.MODEL, s2_lists.PAIRS))

    def test_v1s_own_picks_pass(self):
        ok = {"v1": {f"{b},{mb}": s2_lists.V1[(b, mb)] for b, mb in s2_lists.PAIRS}}
        self.assertEqual(s2_picks.check(ok, s2_lists.MODEL, s2_lists.PAIRS), [])

    def test_output_keys_are_what_s2_lists_reads(self):
        """s2_lists.py looks picks up as "batch,mb". A different key spelling would read as a
        missing pick and the --picks completeness check would reject the file."""
        self.assertEqual(sorted(s2_picks.VERSIONS), ["control1", "control2", "v11"])
        for b, mb in s2_lists.PAIRS:
            self.assertRegex(f"{b},{mb}", r"^\d+,\d+$")


def fake_export(root, rows):
    d = os.path.join(root, sc.STAGES[0], "runs", "r1", "gpu2", "0_qwen_14b")
    os.makedirs(d)
    with open(os.path.join(d, "mig_benchmark_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["batch_size", "microbatch_size", "split", "status",
                                          "total_latency_ms"])
        w.writeheader()
        w.writerows(rows)
    return root


class Confirm(unittest.TestCase):
    """The stage SCORING.md:812 requires: a second run of the 3% group and of every pick."""

    def rows(self, pair, splits, times, runs=1):
        return [dict(batch_size=pair[0], microbatch_size=pair[1], split=str(s), status="ok",
                     total_latency_ms=t * 1000.0)
                for s, t in zip(splits, times) for _ in range(runs)]

    def test_a_pick_outside_the_3pc_group_is_still_confirmed(self):
        """The case that matters most: a version whose pick is slow needs two runs just as much as
        a fast one, or its regret rests on a single measurement."""
        pair = PLAIN_PAIR
        v1, gpipe = s2_lists.V1[pair], s2_lists.GPIPE[pair]
        other = [30, 10, 4, 4]
        splits = [other, v1, gpipe]
        chosen, _, missing = sc.list_for_pair(
            pair, self.group(self.rows(pair, splits, [100.0, 200.0, 300.0])), {})
        got = {tuple(s) for s, _ in chosen}
        self.assertIn(tuple(v1), got)
        self.assertIn(tuple(gpipe), got)
        self.assertEqual(missing, [])

    def test_the_3pc_group_is_included(self):
        pair = PLAIN_PAIR
        near = [30, 10, 4, 4]
        splits = [s2_lists.V1[pair], near, s2_lists.GPIPE[pair]]
        chosen, _, _ = sc.list_for_pair(pair, self.group(self.rows(pair, splits, [100.0, 102.0, 300.0])), {})
        self.assertIn(tuple(near), {tuple(s) for s, _ in chosen})

    def test_a_split_already_measured_twice_is_not_run_a_third_time(self):
        pair = PLAIN_PAIR
        v1 = s2_lists.V1[pair]
        g = self.group(self.rows(pair, [v1], [100.0], runs=2)
                       + self.rows(pair, [s2_lists.GPIPE[pair]], [101.0]))
        chosen, thirds, _ = sc.list_for_pair(pair, g, {})
        self.assertNotIn(tuple(v1), {tuple(s) for s, _ in chosen})
        self.assertEqual(thirds, 1)

    def test_an_unmeasured_pick_is_reported_not_skipped(self):
        """A pick the first run never measured cannot be confirmed. Dropping it in silence would
        leave a version scored on one run with nothing saying so."""
        pair = PLAIN_PAIR
        extra = {"v11": {f"{pair[0]},{pair[1]}": [30, 10, 4, 4]}}
        g = self.group(self.rows(pair, [s2_lists.V1[pair], s2_lists.GPIPE[pair]], [100.0, 101.0]))
        _, _, missing = sc.list_for_pair(pair, g, extra)
        self.assertEqual([(p, t) for p, t in missing], [([30, 10, 4, 4], "v11")])

    def test_every_version_in_picks_json_is_forced_in(self):
        pair = PLAIN_PAIR
        picks = {"control1": [30, 10, 4, 4], "control2": [29, 11, 4, 4], "v11": [28, 12, 4, 4]}
        extra = {k: {f"{pair[0]},{pair[1]}": v} for k, v in picks.items()}
        splits = [s2_lists.V1[pair], s2_lists.GPIPE[pair]] + list(picks.values())
        g = self.group(self.rows(pair, splits, [100.0, 400.0, 401.0, 402.0, 403.0]))
        chosen, _, missing = sc.list_for_pair(pair, g, extra)
        got = {tuple(s) for s, _ in chosen}
        self.assertEqual(missing, [])
        for v in picks.values():
            self.assertIn(tuple(v), got)

    def test_the_module_keeps_every_pair_on_gpu_2(self):
        """The fresh pairs ran on GPU 2 (s2_lists.LANE_JOBS). A confirmation on another GPU would
        compare two runs from different cards."""
        self.assertEqual(sc.GPU, 2)
        self.assertEqual(len(sc.LANES), 4, "the planner builds one lane per LANES entry")

    def test_end_to_end_writes_a_module_the_launcher_can_load(self):
        pair = PLAIN_PAIR
        rows = self.rows(pair, [s2_lists.V1[pair], s2_lists.GPIPE[pair], [30, 10, 4, 4]],
                         [100.0, 101.0, 300.0])
        with tempfile.TemporaryDirectory() as tmp:
            fake_export(tmp, rows)
            out = os.path.join(tmp, "s2_confirm_split_order.py")
            # --picks is mandatory and must name all 18: a short file would leave a version
            # confirmed on one run only (review 2026-12-14)
            pj = os.path.join(tmp, "picks.json")
            with open(pj, "w") as f:
                json.dump({v: {f"{b},{mb}": s2_lists.V1[(b, mb)] for b, mb in s2_lists.PAIRS}
                           for v in ("control1", "control2", "v11")}, f)
            p = subprocess.run([sys.executable, os.path.join(REPO, "s2_confirm_lists.py"),
                                "--runs", tmp, "--picks", pj, "--out", out],
                               capture_output=True, text=True, timeout=300)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            ns = {}
            exec(open(out).read(), ns)
            self.assertEqual(len(ns["LANE_JOBS"]), len(ns["LANES"]))
            scheduled = [(m, pr) for lane in ns["LANE_JOBS"][:len(ns["LANES"])] for m, pr in lane]
            self.assertTrue(scheduled, "nothing scheduled")
            self.assertTrue(all(ns["ALL"][m][pr] for m, pr in scheduled))

    def test_the_combined_stages_export_name_is_found(self):
        """s_study.sh records every stage as "s1_<stage>", so the fresh pairs land in s1_combined/
        when they run beside stage C and s1_freshpair/ when they run alone. Hardcoding one of them
        left the confirmation unable to find its own input (review 2026-12-14)."""
        self.assertIn("s1_combined", sc.STAGES)
        self.assertIn("s1_freshpair", sc.STAGES)
        pair = PLAIN_PAIR
        rows = self.rows(pair, [s2_lists.V1[pair]], [100.0])
        for stage in ("s1_combined", "s1_freshpair"):
            with tempfile.TemporaryDirectory() as tmp:
                d = os.path.join(tmp, stage, "runs", "r1", "gpu2", "0_qwen_14b")
                os.makedirs(d)
                with open(os.path.join(d, "mig_benchmark_results.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["batch_size", "microbatch_size", "split",
                                                      "status", "total_latency_ms"])
                    w.writeheader()
                    w.writerows(rows)
                data, files = sc.read_fresh(tmp)
                self.assertEqual(files, 1, stage)
                self.assertIn(pair, data)

    def test_other_models_in_the_same_export_are_ignored(self):
        """The combined stage's export also holds GPUs 0/1/3's stage C results. Reading those in
        would invent pairs and splits the fresh-pair run never measured."""
        pair = PLAIN_PAIR
        with tempfile.TemporaryDirectory() as tmp:
            for lane, model in ((2, "qwen_14b"), (0, "vicuna_13b")):
                d = os.path.join(tmp, "s1_combined", "runs", "r1", f"gpu{lane}", f"0_{model}")
                os.makedirs(d)
                with open(os.path.join(d, "mig_benchmark_results.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["batch_size", "microbatch_size", "split",
                                                      "status", "total_latency_ms"])
                    w.writeheader()
                    w.writerows(self.rows(pair, [[9, 9, 9, 9]] if model != "qwen_14b"
                                          else [s2_lists.V1[pair]], [100.0]))
            data, files = sc.read_fresh(tmp)
            self.assertEqual(files, 1, "only the fresh-pair model's CSV should be read")
            self.assertEqual({tuple(eval(s)) for s in data[pair]}, {tuple(s2_lists.V1[pair])})

    def test_an_incomplete_picks_file_is_refused(self):
        """Dropping v1.1 took the confirmation from 28 configs to 23 without a word, leaving
        v1.1's regret on one run. Run 2 is the last chance to measure these."""
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            fake_export(tmp, self.rows(PLAIN_PAIR, [s2_lists.V1[PLAIN_PAIR]], [100.0]))
            pj = os.path.join(tmp, "picks.json")
            with open(pj, "w") as f:  # control1/control2 only: v11 missing
                json.dump({v: {f"{b},{mb}": s2_lists.V1[(b, mb)] for b, mb in s2_lists.PAIRS}
                           for v in ("control1", "control2")}, f)
            p = subprocess.run([sys.executable, os.path.join(REPO, "s2_confirm_lists.py"),
                                "--runs", tmp, "--picks", pj,
                                "--out", os.path.join(tmp, "o.py")],
                               capture_output=True, text=True, timeout=300)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("missing 6 of 18", p.stdout + p.stderr)

    def test_picks_are_required(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            fake_export(tmp, self.rows(PLAIN_PAIR, [s2_lists.V1[PLAIN_PAIR]], [100.0]))
            p = subprocess.run([sys.executable, os.path.join(REPO, "s2_confirm_lists.py"),
                                "--runs", tmp, "--out", os.path.join(tmp, "o.py")],
                               capture_output=True, text=True, timeout=300)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--picks is required", p.stdout + p.stderr)

    def test_no_results_stops_instead_of_writing_an_empty_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                sc.read_fresh(tmp)

    @staticmethod
    def group(rows):
        out = {}
        for r in rows:
            out.setdefault(r["split"], []).append(r["total_latency_ms"] / 1000.0)
        return out


@unittest.skipIf(s2_picks is None, "needs PuLP")
class PipelineLaunch(unittest.TestCase):
    """v1.2's launch constant from trace_bench.py's per-layer CSVs (SCORING.md, "S2 v1.2")."""

    def run_dir(self, ranks=(0, 1, 2, 3)):
        d = tempfile.mkdtemp()
        job = os.path.join(d, "gpu2", "01_vicuna_13b")
        os.makedirs(job)
        for r in ranks:
            with open(os.path.join(job, f"layer_latency_rank{r}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["split", "batch", "mb", "rank", "step", "mb_idx", "layer", "layer_ms", "cpu_launch_ms"])
                w.writerow(["20_11_5_4", 16, 4, r, 0, 0, 0, 9, 99.0])  # prefill: ignored
                w.writerow(["20_11_5_4", 16, 8, r, 1, 0, 0, 9, 99.0])  # the other pair: ignored
                for step, ms in ((1, 0.7), (17, 0.8 + 0.01 * r), (33, 5.0)):
                    w.writerow(["20_11_5_4", 16, 4, r, step, 0, 0, 9, ms])
        return d

    def test_median_of_rank_medians_per_kernel(self):
        us, ranks = s2_picks.launch_from_run(self.run_dir(), 2)
        self.assertEqual({r: round(v, 4) for r, v in ranks.items()}, {0: 0.8, 1: 0.81, 2: 0.82, 3: 0.83})
        self.assertAlmostEqual(us, 815 / 40)

    def test_a_missing_rank_is_refused(self):
        with self.assertRaises(SystemExit):
            s2_picks.launch_from_run(self.run_dir((0, 1, 2)), 2)


class OptionalVersion(unittest.TestCase):
    """v1.2's pick runs in run 1; its one-layer moves wait for run 2 (run 1 must end before 1 am)."""
    PAIR, V12, MOVE = (24, 2), (26, 13, 6, 3), (27, 12, 6, 3)

    def test_run_1_takes_the_pick_not_its_moves(self):
        got = [tuple(s) for s, _ in s2_lists.list_for_pair(*self.PAIR, {"v12": {"24,2": list(self.V12)}})[0]]
        self.assertIn(self.V12, got)
        self.assertNotIn(self.MOVE, got)

    def test_the_confirmation_adds_the_unmeasured_moves(self):
        run1 = [tuple(s) for s, _ in s2_lists.list_for_pair(*self.PAIR, {"v12": {"24,2": list(self.V12)}})[0]]
        splits = {str(list(s)): [100.0 + i * 10] for i, s in enumerate(run1)}
        got, _, _ = sc.list_for_pair(self.PAIR, splits, {"v12": {"24,2": list(self.V12)}})
        moves = [tuple(s) for s, tag in got if tag == "v1.2 move"]
        self.assertIn(self.MOVE, moves)
        self.assertFalse(set(moves) & set(run1))  # nothing run 1 measured is called a new move


if __name__ == "__main__":
    unittest.main()
