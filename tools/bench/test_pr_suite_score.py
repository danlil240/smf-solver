"""Tests for tools/bench/pr_suite/score.py on synthetic records."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent / "pr_suite"))

from score import render, score, sign_test  # noqa: E402


def rec(arm, t=10.0, *, part="ipopt1", problem="p", rep=0, ok=True, iters=100, obj=1.0, smf=None):
    return dict(part=part, problem=problem, arm=arm, rep=rep, ok=ok, status="Optimal" if ok else "Failed", iters=iters, obj=obj, t=t, smf=smf)


def verdict(records, part="ipopt1", names=("p",), **kw):
    return score(records, {part: list(names)}, **kw)


def starts(base_ok, head_ok):
    return [rec(a, 1.0, part="asb1", rep=i, ok=o) for a, l in (("base", base_ok), ("head", head_ok)) for i, o in enumerate(l)]


class TestPrSuiteScore(unittest.TestCase):
    def check(self, result, *fails):
        self.assertEqual(result["verdict"], "FAIL" if fails else "PASS", result["fails"])
        self.assertEqual(len(result["fails"]), len(fails), result["fails"])
        for text, got in zip(fails, result["fails"]):
            self.assertIn(text, got)

    def test_equal_versions_pass(self):
        self.check(verdict([rec("base"), rec("head")]))

    def test_lost_in_every_repeat_fails_once_solved_passes(self):
        b = [rec("base", rep=i) for i in range(3)]
        self.check(verdict(b + [rec("head", rep=i, ok=False) for i in range(3)]), "lost")
        self.check(verdict(b + [rec("head", rep=i, ok=i == 1) for i in range(3)]))

    def test_problem_that_neither_solves_still_counts_for_the_time(self):
        r = verdict([rec("base", ok=False), rec("head", 12.0, ok=False)])
        self.check(r, "1.20 of the time", "on average")

    def test_missing_problem_or_arm_fails(self):
        self.check(verdict([rec("base")]), "not run")
        self.check(verdict([rec("base"), rec("head")], names=("p", "q")), "q: not run")

    def test_objective(self):
        self.check(verdict([rec("base"), rec("head", obj=1.001)]), "objective")
        self.check(verdict([rec("base"), rec("head", obj=1.001)], tolerance={"p": 1e-2}))

    def test_average_limit(self):
        names = [f"p{i}" for i in range(10)]
        def run(x): return verdict([rec(a, 10.0 * (x if a == "head" else 1), problem=n) for n in names for a in ("base", "head")], names=names)
        self.check(run(1.015))
        self.check(run(1.03), "1.030 of the time on average")

    def test_one_slow_problem_inside_the_scatter_of_the_base_passes(self):
        names = ["p"] + [f"q{i}" for i in range(20)]
        rest = [rec(a, problem=n) for n in names[1:] for a in ("base", "head")]
        slow = [rec("head", t, rep=i) for i, t in enumerate((11.5, 11.6, 11.7))]
        self.check(verdict(rest + slow + [rec("base", t, rep=i) for i, t in enumerate((10, 10, 10.1))], names=names), "p: 1.16")
        self.check(verdict(rest + slow + [rec("base", t, rep=i) for i, t in enumerate((10, 10, 11.8))], names=names))

    def test_tiny_times_do_not_decide(self):
        self.check(verdict([rec("base", 0.010), rec("head", 0.012)]))

    def test_other_iteration_count_is_timed_per_iteration(self):
        names = ["p"] + [f"q{i}" for i in range(20)]
        rest = [rec(a, problem=n) for n in names[1:] for a in ("base", "head")]
        r = verdict(rest + [rec("base"), rec("head", 15.0, iters=150)], names=names)
        self.check(r)
        self.assertAlmostEqual(r["rows"][0]["ratio"], 1.0)

    def test_time_in_smf_counts_by_itself(self):
        names = ["p"] + [f"q{i}" for i in range(60)]

        def run(base, head, t=200.0):
            cells = {n: (base, head) if n == "p" else (1.0, 1.0) for n in names}
            return verdict([rec(a, t, problem=n, smf=s) for n, x in cells.items() for a, s in zip(("base", "head"), x)], names=names)

        self.check(run(0.30, 0.31))
        r = run(0.30, 0.60)                          # lost in 200 s of function evaluations
        self.check(r, "p: 1.94 of the time in smf")
        self.assertIn("1.94", render(r))
        self.check(run(0.10, 0.13))                  # 30 ms: scatter

    def test_average_time_in_smf(self):
        names = [f"p{i}" for i in range(10)]
        r = verdict([rec(a, 10.0, problem=n, smf=1.05 if a == "head" else 1.0) for n in names for a in ("base", "head")], names=names)
        self.check(r, "1.049 of the time in smf on average")

    def test_more_iterations_everywhere_fail(self):
        self.check(verdict([rec("base"), rec("head", 11.0, iters=110)]), "iterations on average")

    def test_matrices_count_in_milliseconds(self):
        names = ["p"] + [f"q{i}" for i in range(60)]

        def run(base, head, part="mat1"):
            cells = {n: (base, head) if n == "p" else (0.5, 0.5) for n in names}
            return verdict([rec(a, t, part=part, problem=n, iters=1) for n, ts in cells.items() for a, t in zip(("base", "head"), ts)], part, names)

        self.check(run(0.010, 0.025))                # 15 ms: scatter
        self.check(run(0.040, 0.080), "p: 1.80 of the time")
        self.check(run(0.040, 0.080, "ipopt1"))
        self.check(run(0.4, 0.46, "session1"))       # extrapolated to 25 factorizations: 0.1 s does not count
        self.check(run(1.0, 1.5, "session1"), "p: 1.50 of the time")

    def test_one_outlier_among_many_runs_decides_nothing(self):
        names = ["p"] + [f"q{i}" for i in range(60)]
        rest = [rec(a, 0.5, part="mat8", problem=n, iters=1) for n in names[1:] for a in ("base", "head")]

        def run(base, head):
            return verdict(rest + [rec(a, t, part="mat8", rep=i, iters=1) for a, l in (("base", base), ("head", head)) for i, t in enumerate(l)], "mat8", names)

        quiet = [0.13, 0.12, 0.13, 0.12, 0.13, 0.12]
        self.check(run([0.19] + quiet, [0.18] * 7), "p: 1.")
        self.check(run([0.19, 0.19] + quiet[1:], [0.18] * 7))      # two of seven: scatter
        self.check(run([0.19] + quiet[:2], [0.18] * 3))            # too few runs to call it an outlier

    def test_matrix_report_shows_what_stands_out(self):
        records = [rec(a, 0.5 * (2 if a == "head" and n == "bad" else 1), part="mat1", problem=n, iters=1) for n in ("bad", "fine") for a in ("base", "head")]
        text = render(verdict(records, "mat1", ("bad", "fine")))
        self.assertIn("| mat1 | bad |", text)
        self.assertNotIn("| mat1 | fine |", text)

    def test_starts(self):
        self.assertAlmostEqual(sign_test(7, 0), 1 / 128)
        self.check(verdict(starts([True] * 20, [True] * 14 + [False] * 6), "asb1"))
        r = verdict(starts([True] * 20, [True] * 10 + [False] * 10), "asb1")
        self.check(r, "10 starts lost, 0 gained", "in all")
        # as many gained as lost: scatter
        self.check(verdict(starts([True, False] * 20, [False, True] * 20), "asb1"))

    def test_limits_do_not_depend_on_the_order(self):
        timed = [rec(a, 1.0, problem="timed", smf=0.5) for a in ("base", "head")]
        other = [rec("base", 0.20), rec("head", 0.27)]                  # 70 ms: under the limit for the whole time
        rest = [rec(a, problem=f"q{i}") for i in range(60) for a in ("base", "head")]
        names = [f"q{i}" for i in range(60)]
        self.check(verdict(timed + other + rest, names=["p", "timed"] + names))
        self.check(verdict(timed + other + rest, names=["timed", "p"] + names))

    def test_all_starts_are_needed(self):
        half = starts([True] * 10, [True] * 9)
        self.check(verdict(starts([True] * 10, [True] * 10), "asb1", starts={"p": 10}))
        self.check(verdict(half, "asb1", starts={"p": 10}), "p: 1 of 10 starts not run")

    def test_objective_of_starts(self):
        def run(base, head):
            return verdict([rec(a, 1.0, part="asb1", rep=i, obj=o) for a, l in (("base", base), ("head", head)) for i, o in enumerate(l)], "asb1")

        self.check(run([1.0] * 20, [1.0] * 19 + [1.00001]))
        self.check(run([1.0] * 20, [1.0] * 19 + [0.9]), "1 starts with another objective")    # the base has one optimum
        self.check(run([1.0], [100.0]), "1 starts with another objective")
        many = [1.0, 2.0] * 20                                                                # local optima
        self.check(run(many, many[1:] + many[:1]))
        self.check(run(many, [2.0] * 40), "20 starts with a worse objective, 0 with a better one")
        self.check(run(many, [1.0] * 40))

    def test_render(self):
        text = render(verdict([rec("base"), rec("head", ok=False)]), "abc")
        self.assertTrue(text.startswith("# FAIL abc"))
        self.assertIn("| ipopt1 | p | 1/1 | 0/1 |", text)


if __name__ == "__main__":
    unittest.main()
