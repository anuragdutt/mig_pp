"""The gap probe's divisor: compute kernels, not kernels including copies (fix 2026-12-13).

boundary_gap() needs a GPU, so this drives its arithmetic with a stub `kernels` and checks that the
recorded gap is (span - kernel_us) / compute kernels, and that probe_constants warns when the probe's
per-layer compute count disagrees with the op list's count, predates the fix, or has no layer
count to divide by. The arithmetic case reads the divisor out of measure_common's own source, so it
fails if production goes back to dividing by the count including copies.
"""
import io, os, sys, unittest, contextlib
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "mig_pp", "milp")]
import probe_constants


class GapDivisor(unittest.TestCase):
    def test_production_divides_by_the_compute_count(self):
        """measure_common must divide by `kernels` (copies=False), not `kernels_all`."""
        src = open(os.path.join(REPO, "mig_pp", "milp", "measure_common.py")).read()
        body = src[src.index("def boundary_gap("):src.index("\ndef ", src.index("def boundary_gap(") + 10)]
        for mode in ("queued", "live"):
            line = [l for l in body.splitlines() if f'med["gap_{mode}_us_per_kernel"]' in l][0]
            self.assertIn('/ med["kernels"]', line, line)
            self.assertNotIn("kernels_all", line, line)
        # both counts from ONE profiled run, so they cannot describe two different kernel choices
        self.assertEqual(body.count("kernels(stack"), 1, "the stack must be profiled once")
        self.assertIn('kernels(stack, copies=True, detail=True)', body)
        self.assertIn('startswith(("Memcpy", "Memset"))', body)  # compute count = that list, filtered
        self.assertIn('med["kernel_names"]', body)  # the cause is measured, not inferred

    def test_divisor_is_the_compute_count(self):
        # one 8-layer stack: 320 compute kernels (40/layer), 384 with copies; span - kernels = 1360 us idle
        compute, with_copies, span, kernel_us = 320, 384, 12000.0, 10640.0
        gap_fixed = (span - kernel_us) / compute          # the fix
        gap_old = (span - kernel_us) / with_copies        # what was recorded before
        self.assertAlmostEqual(gap_fixed, 4.25)
        self.assertAlmostEqual(gap_old, 3.5416666, places=5)
        # the ILP charges gap x kernels_per_layer(40) per layer; only the fixed divisor reproduces the
        # measured idle per layer (1360/8 = 170 us)
        self.assertAlmostEqual(gap_fixed * 40, (span - kernel_us) / 8, places=6)
        self.assertNotAlmostEqual(gap_old * 40, (span - kernel_us) / 8, places=1)

    def _problems(self, gap_row, layers=8, ops_layer=None, expect_mb=(8,), expect_slices=None):
        slice_set = {"boundary_gap": {"8": gap_row}}
        if layers is not None:
            slice_set["boundary_gap_layers"] = layers
        consts = {"kernels_per_layer": 40, "slices": {40: slice_set}}
        return " | ".join(probe_constants.gap_count_problems(
            consts, ops_layer, expect_mb=expect_mb, expect_slices=expect_slices))

    def test_warns_when_count_disagrees(self):
        row = {"kernels": 384, "kernels_all": 384, "gap_queued_us_per_kernel": 1.0,
               "gap_live_us_per_kernel": 3.5}
        out = self._problems(row)  # 384/8 = 48 per layer vs the op list's 40
        self.assertIn("scaled wrong", out, out)

    def test_mismatch_is_caught_without_being_told_the_op_count(self):
        """The 2026-12-13 review's finding: a check that needs an argument the loader cannot pass is a
        check that never runs. The default op count comes from the probe's own stack shape."""
        row = {"kernels": 384, "kernels_all": 384, "gap_queued_us_per_kernel": 1.0,
               "gap_live_us_per_kernel": 3.5}
        self.assertIn("scaled wrong", self._problems(row))  # no ops_layer passed

    def test_catches_one_extra_kernel_per_layer(self):
        """41 vs 40: a flash-attention split-KV combine the op list does not model would look like this."""
        row = {"kernels": 41 * 8, "kernels_all": 41 * 8, "gap_queued_us_per_kernel": 1.0,
               "gap_live_us_per_kernel": 4.0, "kernel_names": {"flash_fwd_splitkv_combine": 8}}
        out = self._problems(row)
        self.assertIn("41.0 compute", out, out)
        self.assertIn("splitkv", out, out)

    def test_warns_on_a_microbatch_size_not_measured(self):
        row = {"kernels": 320, "kernels_all": 384, "gap_queued_us_per_kernel": 1.0,
               "gap_live_us_per_kernel": 4.25}
        out = self._problems(row, expect_mb=(1, 2, 4, 8, 16, 32))
        self.assertIn("microbatch 1, 2, 4, 16, 32 not measured", out, out)

    def test_warns_on_a_missing_slice_and_a_slice_without_any_gap(self):
        consts = {"kernels_per_layer": 40, "slices": {40: {}}}
        out = " | ".join(probe_constants.gap_count_problems(
            consts, expect_mb=(8,), expect_slices=(40, 20, 10)))
        self.assertIn("20GB: slice missing", out, out)
        self.assertIn("10GB: slice missing", out, out)
        self.assertIn("40GB: no boundary_gap measured", out, out)

    def test_op_count_for_the_probe_stack(self):
        """The default must be the op-list count for gap_layer_set's shapes, not a hardcoded number."""
        self.assertEqual(probe_constants.gap_stack_ops(),
                         len(probe_constants.layer_ops.layer_ops_from_shape(
                             probe_constants.GAP_STACK_SHAPE, 1, 320)))

    def test_warns_when_the_layer_count_is_missing(self):
        row = {"kernels": 320, "kernels_all": 384, "gap_queued_us_per_kernel": 1.0,
               "gap_live_us_per_kernel": 4.25}
        self.assertIn("no layer count", self._problems(row, layers=None))

    def test_quiet_when_count_agrees(self):
        row = {"kernels": 320, "kernels_all": 384, "gap_queued_us_per_kernel": 1.0,
               "gap_live_us_per_kernel": 4.25}
        out = self._problems(row)  # 320/8 = 40 per layer
        self.assertNotIn("scaled wrong", out, out)
        self.assertEqual(out, "", out)

    def test_warns_on_probe_from_before_the_fix(self):
        row = {"kernels": 320, "gap_queued_us_per_kernel": 1.0, "gap_live_us_per_kernel": 4.25}
        out = self._problems(row)  # no kernels_all: measured under the old convention
        self.assertIn("2026-12-13", out, out)


if __name__ == "__main__":
    unittest.main()
