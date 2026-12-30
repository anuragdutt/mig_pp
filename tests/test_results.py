"""results/: the paper's numbers come out of oracle_v2/ + results/picks/ unchanged.

score.py's v1 regret distributions and acceptance numbers (mig_pp/milp/SCORING.md, the decision of
2026-12-28 and the per-model results); freeze.py's picks reproduced by the ILPs (needs PuLP < 3,
~1 min; skipped without it).

    .venv/bin/python -m unittest tests/test_results.py -v
"""
import os
import statistics
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "results"), os.path.join(ROOT, "results", "picks"), ROOT]
import score  # noqa: E402

ORACLE = os.path.join(ROOT, "oracle_v2")


def summary(modules, method="graph"):
    rows = [r for rs in score.score_group(ORACLE, modules).values() for r in rs]
    n, at, med, mean, p90, worst = score.distribution(score.regrets(rows, method))
    return dict(n=n, at=at, median=round(med, 2), mean=round(mean, 2), p90=round(p90, 2), worst=round(worst, 2),
                local_optima=sum(r["local_optimum"] for r in rows if r.get("best")))


class Distributions(unittest.TestCase):
    def test_fresh_pairs(self):
        s = summary(["sxm4_fresh"])
        self.assertEqual((s["n"], [s["at"][lv] for lv in score.LEVELS]), (24, [13, 18, 20, 21, 24, 24]))
        self.assertEqual((s["median"], s["mean"], s["p90"], s["worst"]), (0.00, 0.88, 3.70, 4.30))
        self.assertEqual(s["local_optima"], 21)

    def test_s1(self):
        s = summary(["sxm4_s1"])
        self.assertEqual((s["n"], [s["at"][lv] for lv in score.LEVELS]), (56, [13, 37, 45, 51, 56, 56]))
        self.assertEqual((s["median"], s["mean"], s["p90"], s["worst"]), (0.73, 1.11, 2.87, 4.91))
        self.assertEqual(s["local_optima"], 54)

    def test_s1_baselines(self):
        for method, n, median, worst in (("gpipe", 56, 3.51, 16.45), ("memory", 56, 12.04, 25.77),
                                         ("gpc", 42, 20.44, 32.13), ("even", 10, 53.28, 56.98)):
            s = summary(["sxm4_s1"], method)
            self.assertEqual((s["n"], s["median"], s["worst"]), (n, median, worst), method)

    def test_pcie_blind_and_held_out(self):
        s = summary(["pcie_mistral_7b", "pcie_qwen_7b"])
        self.assertEqual((s["n"], [s["at"][lv] for lv in score.LEVELS]), (18, [5, 10, 16, 18, 18, 18]))
        self.assertEqual((s["median"], s["mean"], s["worst"]), (0.68, 0.88, 2.62))

    def test_pcie_acceptance(self):
        # pre-registered: >= 7 of 9 in the 2% group, median <= 1%, worst <= 3%
        for module, in2, median, worst in (("pcie_mistral_7b", 8, 0.48, 2.62), ("pcie_qwen_7b", 8, 0.77, 2.16)):
            rows = [r for rs in score.score_group(ORACLE, [module]).values() for r in rs]
            v1 = score.regrets(rows, "graph")
            self.assertEqual((sum(x <= 2.0 for x in v1), round(statistics.median(v1), 2), round(max(v1), 2)),
                             (in2, median, worst), module)

    def test_llama_incomplete(self):
        rows = [r for rs in score.score_group(ORACLE, ["pcie_llama_7b"]).values() for r in rs]
        self.assertEqual([r["pair"] for r in rows if not r.get("best")], [(32, 4)])


try:
    import pulp  # noqa: F401
    import freeze
except ImportError:
    freeze = None


@unittest.skipIf(freeze is None, "PuLP not importable")
class Freeze(unittest.TestCase):
    def test_every_pick_reproduces(self):
        import importlib
        for name in ("pcie_vicuna_7b", "pcie_mistral_7b", "pcie_qwen_7b", "pcie_llama_7b", "sxm4_s1", "sxm4_fresh"):
            self.assertEqual(freeze.check(importlib.import_module(name)), [], name)


if __name__ == "__main__":
    unittest.main()
