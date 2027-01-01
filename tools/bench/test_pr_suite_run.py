"""Tests for tools/bench/pr_suite/run.py: reading the logs, and the number of repeats."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent / "pr_suite"))

from run import PROBLEMS, parse, wanted  # noqa: E402

IPOPT = """
Number of Iterations....: 35

                                   (scaled)                 (unscaled)
Objective...............:   5.3319998847e-01    9.1414671e+00
OverallAlgorithm....................:      0.340 (sys:      0.014 wall:      0.355)
EXIT: Optimal Solution Found.
"""
UNO = """
Optimization status:\t\t\tSuccess
Solution status:\t\t\tFeasible KKT point
Objective value:\t\t\t2.720975
Iterations:\t\t\t\t16
Solve time:\t\t\t\t14.66435s
"""


def run(t, ok=True):
    return dict(t=t, ok=ok)


class TestPrSuiteRun(unittest.TestCase):
    def test_ipopt_log(self):
        self.assertEqual(parse("ipopt", IPOPT), dict(iters=35, obj=9.1414671, t=0.355, status="Optimal Solution Found.", ok=True))
        r = parse("ipopt", IPOPT.replace("Optimal Solution Found.", "Maximum Number of Iterations Exceeded."))
        self.assertEqual((r["ok"], r["iters"]), (False, 35))

    def test_uno_log(self):
        self.assertEqual(parse("uno", UNO), dict(iters=16, obj=2.720975, t=14.66435, status="Success", ok=True))
        self.assertFalse(parse("uno", UNO.replace("Feasible KKT point", "Infeasible stationary point"))["ok"])
        self.assertFalse(parse("uno", UNO.replace("Success", "Iteration limit"))["ok"])

    def test_crash_is_not_a_result(self):
        r = parse("ipopt", "Segmentation fault")
        self.assertFalse(r["ok"])
        self.assertIn("Segmentation fault", r["status"])

    def test_repeats(self):
        self.assertEqual(wanted([], []), 1)
        self.assertEqual(wanted([run(2)], [run(2)]), 3)
        self.assertEqual(wanted([run(60)], [run(60)]), 1)
        self.assertEqual(wanted([run(60)], [run(60, False)]), 3)
        self.assertEqual(wanted([run(2500)], [run(2500, False)]), 1)
        self.assertEqual(wanted([run(60)], [run(None, False)]), 1)  # ran into the time limit

    def test_problem_lists(self):
        self.assertEqual(len(set(PROBLEMS["ipopt"])), 45)
        self.assertEqual(len(set(PROBLEMS["uno"])), 13)
        self.assertEqual(len(PROBLEMS["asb"]), 8)


if __name__ == "__main__":
    unittest.main()
