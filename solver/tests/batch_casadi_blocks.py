"""Writes the blocks of test_batch_casadi.cpp, and what CasADi computes for them.

    python batch_casadi_blocks.py <folder of casadi_blocks.py> <header>
"""
import sys

sys.path.insert(0, sys.argv[1])
import casadi as ca
import numpy as np
from casadi_blocks import Block, write_header


def hs071():
    x = ca.SX.sym("x", 4)
    return Block("hs071", x, objective=x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2], rows=ca.vertcat(ca.fabs(x[0] * x[1] * x[2] * x[3]), ca.sumsqr(x)))


def functions():
    """Every operation there is code for, each at a point where it is smooth."""
    x, p = ca.SX.sym("x", 3), ca.SX.sym("p", 2)
    a, b, c = x[0], x[1], x[2]
    rows = [ca.sin(a) * ca.cos(a), ca.tan(b), ca.asin(0.5 * a), ca.acos(0.3 * b), ca.atan(c), ca.atan2(a, c), ca.sinh(a), ca.cosh(b), ca.tanh(c),
            ca.asinh(a), ca.acosh(2 + b * b), ca.atanh(0.2 * c), ca.exp(a), ca.expm1(b), ca.log(2 + c), ca.log1p(a * a), ca.sqrt(1 + b * b),
            ca.fmin(a, b) * c, ca.fmax(a, b) * c, ca.fabs(c) ** 3, ca.sign(c) * a * a, ca.hypot(a, b), (2 + a) ** c, (2 + b) ** 1.7, p[0] / (3 + a),
            1 / (2 + b), -c * p[1], ca.if_else(ca.logic_or(a < b, ca.logic_not(c <= a)), a * c, b * c), ca.if_else(ca.logic_and(a != 0, b == 2), a, c * c), ca.SX(4.25)]
    return Block("functions", x, p, rows=ca.vertcat(*rows))


def long_chain():
    """Integrates a chain of pendulums, so that the functions are written in several parts."""
    n = 8
    z, h = ca.SX.sym("z", 4 * n), ca.SX.sym("h")
    f = lambda s: ca.vertcat(s[n:], *[-ca.sin(s[i]) - (2 + ca.cos(s[i] - s[i - 1])) * (s[i] - s[i - 1]) - 0.1 * s[n + i] ** 2 for i in range(n)])
    s = z[:2 * n]
    for _ in range(3):
        k1 = f(s)
        k2 = f(s + h / 2 * k1)
        k3 = f(s + h / 2 * k2)
        s = s + h * (k1 + 4 * k2 + k3) / 6
    return Block("long_chain", z, h, objective=ca.sumsqr(ca.sin(s)), rows=s - z[2 * n:])


def objective_only():
    x = ca.SX.sym("x", 2)
    return Block("objective_only", x, objective=(1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2)


blocks = [hs071(), functions(), long_chain(), objective_only()]
if max(b.derivatives.n_instructions() for b in blocks) < 2500:
    sys.exit("long_chain is too short for this test")
write_header(sys.argv[2], blocks, namespace="generated")

rng = np.random.default_rng(3)
lines = ["", "namespace generated {", "/// A point, and CasADi's results there.", "struct Expected {", "    smf::batch::BlockType (*type)();",
         "    std::vector<double> x, p, weight, mult, objective, rows, gradient, jac, hess;", "};", "inline std::vector<Expected> expected() {", "    return {"]
for b in blocks:
    x, p = rng.uniform(0.1, 0.9, b.vars.numel()), rng.uniform(0.2, 0.6, b.params.numel())
    weight, mult = 0.7, rng.uniform(-1, 1, b.rows.numel())
    results = [*b.values(x, p), *b.derivatives(x, p, weight, mult)]
    arrays = [x, p, [weight], mult] + [np.array(r).ravel() for r in results]
    lines.append(f"        {{&{b.name}<smf::batch::kNativeLanes>, " + ", ".join("{" + ", ".join(repr(float(v)) for v in a) + "}" for a in arrays) + "},")
lines += ["    };", "}", "} // namespace generated", ""]
with open(sys.argv[2], "a", encoding="utf-8", newline="\n") as out:
    out.write("\n".join(lines))
