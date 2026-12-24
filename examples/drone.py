"""A drone flies past 20 spheres: the same IPOPT problem with CasADi's default linear solver (MUMPS) and with smf.

    pip install smf-solver casadi
    python drone.py          # 200 time steps
    python drone.py 1000     # a larger problem

Both runs use one thread unless OMP_NUM_THREADS is set.
"""
import os
import random
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import casadi as ca
import smf_solver

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
DT = 6.0 / N

# State: position and velocity. Control: acceleration, against drag.
x, u = ca.MX.sym("x", 6), ca.MX.sym("u", 3)
v = x[3:]
rate = ca.Function("rate", [x, u], [ca.vertcat(v, u - 0.1 * v * ca.sqrt(ca.sumsqr(v) + 1e-6))])
k1 = rate(x, u)
k2 = rate(x + DT / 2 * k1, u)
k3 = rate(x + DT / 2 * k2, u)
k4 = rate(x + DT * k3, u)
step = ca.Function("step", [x, u], [x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)])

X, U = ca.MX.sym("X", 6, N + 1), ca.MX.sym("U", 3, N)
rows = [ca.vec(X[:, 1:] - step.map(N)(X[:, :-1], U))]
random.seed(1)
for _ in range(20):
    centre = ca.DM([random.uniform(1, 9) for _ in range(3)])
    rows.append(ca.sum1((X[:3, :] - centre) ** 2).T)
num_dynamics, num_clearance = 6 * N, 20 * (N + 1)

nlp = {"x": ca.veccat(X, U), "f": DT * ca.sumsqr(U), "g": ca.vertcat(*rows)}
start, goal = [0] * 6, [10, 10, 10, 0, 0, 0]
free = [ca.inf] * (6 * (N - 1))
bounds = {
    "lbx": start + [-b for b in free] + goal + [-6] * (3 * N),
    "ubx": start + free + goal + [6] * (3 * N),
    "lbg": [0] * num_dynamics + [0.8] * num_clearance,  # squared distance to each sphere's centre
    "ubg": [0] * num_dynamics + [ca.inf] * num_clearance,
    "x0": [c for k in range(N + 1) for c in [10 * k / N] * 3 + [1.6] * 3] + [0] * (3 * N),
}

print(f"{nlp['x'].numel()} variables, {nlp['g'].numel()} constraints")
quiet = {"print_time": False, "ipopt": {"print_level": 0, "sb": "yes"}}
seconds = {}
for name, extra in [("MUMPS", {}), ("smf", smf_solver.ipopt_options(native=False))]:
    options = {**quiet, "ipopt": {**quiet["ipopt"], **extra}}
    solver = ca.nlpsol("solver", "ipopt", nlp, options)
    begin = time.perf_counter()
    result = solver(**bounds)
    seconds[name] = time.perf_counter() - begin
    stats = solver.stats()
    print(f"{name:5s}  {seconds[name]:6.2f} s  {stats['iter_count']} iterations  "
          f"objective {float(result['f']):.6f}  {stats['return_status']}")
print(f"smf took {seconds['smf'] / seconds['MUMPS']:.2f} of the time")
