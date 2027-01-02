"""Tests for tools/bench/pr_suite/run.py and matrices.py: reading the logs, and the number of repeats."""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent / "pr_suite"))

from matrices import read_replay, read_session  # noqa: E402
from run import LISTS, PROBLEMS, bench, parse, pause, wanted  # noqa: E402
from score import in_doubt  # noqa: E402

IPOPT = """
Number of Iterations....: 35

                                   (scaled)                 (unscaled)
Objective...............:   5.3319998847e-01    9.1414671e+00
OverallAlgorithm....................:      0.340 (sys:      0.014 wall:      0.355)
LinearSystemSymbolicFactorization..:      0.004 (sys:      0.002 wall:      0.006)
LinearSystemFactorization..........:      0.901 (sys:      0.014 wall:      0.270)
LinearSystemBackSolve..............:      0.054 (sys:      0.001 wall:      0.023)
EXIT: Optimal Solution Found.
"""
# a solver whose answer to every system comes from the environment
FAKE_SMF = """
#include "smf/smf_c.h"
#include <cstdlib>
extern "C" {
void smf_ipm_default_control(smf_ipm_control_t *) {}
int smf_ipm_create(smf_ipm_session_t *) { return 0; }
void smf_ipm_free(smf_ipm_session_t *) {}
int smf_ipm_analyse(smf_ipm_session_t, int, const int *, const int *, const double *, const smf_ipm_control_t *, smf_ipm_info_t *) { return 0; }
int smf_ipm_factor(smf_ipm_session_t, int, const double *, const smf_ipm_control_t *, smf_ipm_info_t *, double *) { return 0; }
int smf_ipm_solve(smf_ipm_session_t, int, int, double *x, int, const smf_ipm_control_t *, smf_ipm_info_t *) {
    const char *answer = std::getenv("ANSWER");
    x[0] = answer ? std::atof(answer) : x[0] / 1e10;
    return 0;
}
}
"""
UNO = """
Optimization status:\t\t\tSuccess
Solution status:\t\t\tFeasible KKT point
Objective value:\t\t\t2.720975
Iterations:\t\t\t\t16
Solve time:\t\t\t\t14.66435s
"""


def run(t, ok=True, smf=None):
    return dict(t=t, ok=ok, iters=10, obj=1.0, status="", smf=smf)


def repeats(base, head):
    return wanted("ipopt8", "p", base, head)


class TestPrSuiteRun(unittest.TestCase):
    def test_ipopt_log(self):
        self.assertEqual(parse("ipopt", IPOPT), dict(iters=35, obj=9.1414671, t=0.355, smf=0.299, status="Optimal Solution Found.", ok=True))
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

    def test_command_between_measurements(self):
        pause({})
        with tempfile.TemporaryDirectory() as d:
            pause({"between": f'echo x > "{d}/ran"'})
            self.assertTrue((pathlib.Path(d) / "ran").exists())
            pause({"between": "exit 3"})

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("c++"), "needs Linux and a C++ compiler")
    def test_session_replay_rejects_useless_solutions(self):
        here = pathlib.Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / "fake.cpp").write_text(FAKE_SMF)
            (d / "a.mtx").write_text("%%MatrixMarket matrix coordinate real symmetric\n1 1 1\n1 1 1e10\n")
            subprocess.run(["c++", "-std=c++17", f"-I{here.parents[1] / 'solver/include'}", str(here / "pr_suite/session_replay.cpp"),
                            str(d / "fake.cpp"), "-o", str(d / "replay")], check=True)

            def accurate(**env):
                run = subprocess.run([str(d / "replay"), str(d / "a.mtx"), "indefinite", "1", "1", "1"], env={**os.environ, **env}, capture_output=True, text=True, check=True)
                return read_session(run.stdout)[0]

            self.assertTrue(accurate())
            for answer in ("nan", "inf", "-inf", "1e305", "7"):
                self.assertFalse(accurate(ANSWER=answer), answer)

    def test_cores_for_the_paired_runs(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = {"cores": [0], "models": []}
            self.assertEqual(bench(pathlib.Path(d), cfg, ["ipopt8"], {"ipopt8": []}), 0)
            with self.assertRaisesRegex(SystemExit, "two cores"):
                bench(pathlib.Path(d), cfg, ["uno1"], {"uno1": ["dtoc2"]})

    def test_repeats(self):
        self.assertEqual(repeats([], []), 1)
        self.assertEqual(repeats([run(2)], [run(2)]), 3)
        self.assertEqual(repeats([run(60)], [run(60)]), 1)
        self.assertEqual(repeats([run(60)], [run(60, False)]), 3)
        self.assertEqual(repeats([run(2500)], [run(2500, False)]), 2)
        self.assertEqual(repeats([run(60)], [run(None, False)]), 1)  # ran into the time limit

    def test_a_slower_problem_runs_again_before_it_counts(self):
        self.assertEqual(repeats([run(191)], [run(235)]), 3)        # equal versions: the machine was disturbed
        self.assertEqual(repeats([run(191)] * 2, [run(235), run(191)]), 3)
        self.assertEqual(repeats([run(2500)], [run(3000)]), 2)
        self.assertEqual(repeats([run(2)] * 3, [run(2.5)] * 3), 5)
        self.assertEqual(repeats([run(2)] * 3, [run(2)] * 3), 3)
        self.assertEqual(repeats([run(191, smf=0.3)], [run(191, smf=0.6)]), 3)  # smf alone is slower

    def test_problem_lists(self):
        self.assertEqual(len(set(PROBLEMS["ipopt"])), 42)
        self.assertEqual(len(set(PROBLEMS["uno"])), 13)
        self.assertEqual(len(PROBLEMS["asb"]), 8)
        m = PROBLEMS["matrices"]
        self.assertEqual(len(set(m["spd"]) | set(m["indefinite"])), 699)
        self.assertEqual(len(set(LISTS["mat"])), 1250)
        self.assertEqual(len(set(LISTS["session"])), 312)

    def test_replay_line(self):
        def line(eta, omega, outcome="Success"):
            return json.dumps(dict(outcome=outcome, wall_ms=12.5, validation=dict(eta_inf=eta, omega=omega)))
        self.assertEqual(read_replay("text\n" + line(1e-17, 1e-16)), (True, "Success", 0.0125))
        self.assertEqual(read_replay(line(1e-17, 1e-5)), (False, "inaccurate (omega 1.0e-05)", 0.0125))
        self.assertEqual(read_replay(line(None, None))[0], False)
        self.assertEqual(read_replay(line(1e-17, 1e-16, "Singular"))[:2], (False, "Singular"))

    def test_session_line(self):
        def line(*errors):
            return json.dumps(dict(n=3, analyse_rc=0, analyse_s=1.0, steps=[dict(rc=0, factor_s=0.3 if i else 0.5, solve_s=0.1, error=e) for i, e in enumerate(errors)]))
        ok, _, t = read_session(line(1e-16, 1e-16, 1e-16))
        self.assertTrue(ok)
        self.assertAlmostEqual(t, 1.0 + 0.6 + 24 * 0.4)
        self.assertFalse(read_session(line(1e-16, 1e-6))[0])
        self.assertFalse(read_session(line(1e-16, -1))[0])     # not solved
        self.assertFalse(read_session(line())[0])

    def test_doubtful_systems_run_again(self):
        def cell(t, ok=True):
            return [dict(t=x, ok=ok, iters=1, obj=0.0, status="") for x in t]
        self.assertFalse(in_doubt("mat1", "p", dict(base=cell([1, 1, 1]), head=cell([1.05, 1.05, 1.05]))))
        self.assertTrue(in_doubt("mat1", "p", dict(base=cell([1, 1, 1]), head=cell([1.3, 1.3, 1.3]))))
        self.assertTrue(in_doubt("mat1", "p", dict(base=cell([1]), head=cell([1], ok=False))))
        # one slow run of the base does not hide a slower head
        self.assertTrue(in_doubt("mat8", "p", dict(base=cell([0.189, 0.132, 0.122]), head=cell([0.197, 0.186, 0.181]))))


if __name__ == "__main__":
    unittest.main()
