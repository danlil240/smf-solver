"""The planners of this suite as batches of similar problems, for smf_batch.

    python batch_planners.py code planner_blocks.hpp                        # their block functions, for bench_batch_planners
    python batch_planners.py data car_50.bin car 50 64 [first seed]         # 64 instances of one planner with N = 50

Every planner is written as a sum of blocks (one interval's dynamics, one node's obstacles, ...). Variables, rows and
bounds are those of p_car_track, p_quad_forest, p_drone_swap and p_truck_trailer; `data` compares f and g with the
original problem at random points. The instances of one file have the same structure and differ in their seed: obstacles
(quadrotor, truck), the track's curvature and the sides its obstacles stand on (car), start and goal positions (drones).
"""
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools" / "batch")]
import casadi as ca
import numpy as np
from casadi_blocks import Block, write_header


def block(name, num_vars, num_params, fn):
    z, p = ca.SX.sym("z", num_vars), ca.SX.sym("p", num_params)
    f, g = fn(z, p)
    return Block(name, z, p, f, g)


def rk4(f, x, u, h):
    k1 = f(x, u); k2 = f(x + h / 2 * k1, u); k3 = f(x + h / 2 * k2, u); k4 = f(x + h * k3, u)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# A planner has types(), its blocks, and model(N, seed) -> (original problem, uses, parameters). A use is (block, variables,
# rows, parameters).
def seq(a, n):
    return list(range(a, a + n))


class Quad:
    @staticmethod
    def types():
        import quadrotor as Q, p_quad_forest as M
        def dyn(z, p):
            T, x, u, xn = z[0], z[1:13], z[13:17], z[17:29]
            h = T * p[0]
            return T * p[0] + 0.05 * ca.sumsqr(u - Q.HOVER) * h, rk4(Q.dynamics, x, u, h) - xn
        def trees(z, p):
            return None, ca.vertcat(*[(z[0] - p[2 * i]) ** 2 + (z[1] - p[2 * i + 1]) ** 2 for i in range(M.N_TREES)])
        return [block("quad_dyn", 29, 1, dyn), block("quad_tree", 2, 2 * M.N_TREES, trees)]

    @staticmethod
    def model(N, seed):
        import p_quad_forest as M
        prob, t = M.build(N, seed), M.forest(seed)
        per, inst, row = 16, [], 0
        for k in range(N):
            b = 1 + k * per
            inst.append(("quad_dyn", [0] + seq(b, 16) + seq(b + per, 12), seq(row, 12), [0])); row += 12
        for k in range(1, N):
            b = 1 + k * per
            inst.append(("quad_tree", [b, b + 1], seq(row, len(t)), seq(1, 2 * len(t)))); row += len(t)
        return prob, inst, np.r_[1.0 / N, t[:, :2].ravel()]


class Drone:
    @staticmethod
    def types():
        import quadrotor as Q
        def dyn(z, p):
            x, u, xn = z[:12], z[12:16], z[16:28]
            return p[0] * ca.sumsqr(u - Q.HOVER), rk4(Q.dynamics, x, u, p[0]) - xn
        def smooth(z, p):
            return 0.01 * ca.sumsqr(z[:4] - z[4:]) / p[0], None
        def pair(z, p):
            P, g = [z[:3], z[3:6], z[6:9]], []
            for d in range(3):
                g.append(P[d][0] ** 2 + P[d][1] ** 2)
                g += [ca.sumsqr(P[d] - P[e]) for e in range(d + 1, 3)]
            return None, ca.vertcat(*g)
        return [block("drone_dyn", 28, 1, dyn), block("drone_smooth", 8, 1, smooth), block("drone_pair", 9, 0, pair)]

    @staticmethod
    def model(N, seed):
        import p_drone_swap as M
        prob = M.build(N, seed)
        X = lambda d, k: k * 48 + d * (16 if k < N else 12)
        inst, row = [], 0
        for d in range(3):
            for k in range(N):
                inst.append(("drone_dyn", seq(X(d, k), 16) + seq(X(d, k + 1), 12), seq(row, 12), [0])); row += 12
                if k > 0:
                    inst.append(("drone_smooth", seq(X(d, k) + 12, 4) + seq(X(d, k - 1) + 12, 4), [], [0]))
        for k in range(1, N):
            inst.append(("drone_pair", sum([seq(X(d, k), 3) for d in range(3)], []), seq(row, 6), [])); row += 6
        return prob, inst, np.array([M.HORIZON / N])


class Truck:
    NTR = 11

    @staticmethod
    def types():
        import p_truck_trailer as M
        obs = M.obstacle_set(0)
        nw = len(obs) - Truck.NTR
        def dyn(z, p):
            T, x, u, xn = z[0], z[1:7], z[7:9], z[9:15]
            h = T * p[0]
            return T * p[0] + 0.1 * h * ca.sumsqr(u), rk4(M.dynamics, x, u, h) - xn
        def clear(z, p):
            x = ca.vertcat(z[0], z[1], z[2], z[3], 0, 0)
            g = [x[2] - x[3]]
            for cx, cy, _ in M.body_circles(x):
                for i, (ox, oy, _) in enumerate(obs):
                    if i >= nw:
                        ox, oy = p[2 * (i - nw)], p[2 * (i - nw) + 1]
                    g.append((cx - ox) ** 2 + (cy - oy) ** 2)
            return None, ca.vertcat(*g)
        def end(x, p):
            tx, ty = x[0] - M.L1 * ca.cos(x[3]), x[1] - M.L1 * ca.sin(x[3])
            return None, ca.vertcat(tx - M.BAY_X, ty - (M.BAY_Y - 2.0), x[3] - np.pi / 2, x[2] - np.pi / 2, x[4], x[5])
        return [block("truck_dyn", 15, 1, dyn), block("truck_clear", 4, 2 * Truck.NTR, clear), block("truck_end", 6, 0, end)]

    @staticmethod
    def model(N, seed):
        import p_truck_trailer as M
        prob, obs = M.build(N, seed), M.obstacle_set(seed)
        per, inst, row, m = 8, [], 0, 1 + 5 * len(obs)
        for k in range(N):
            b = 1 + k * per
            inst.append(("truck_dyn", [0] + seq(b, 8) + seq(b + per, 6), seq(row, 6), [0])); row += 6
        for k in range(1, N + 1):
            inst.append(("truck_clear", seq(1 + k * per, 4), seq(row, m), seq(1, 2 * Truck.NTR))); row += m
        inst.append(("truck_end", seq(1 + N * per, 6), seq(row, 6), []))
        return prob, inst, np.r_[1.0 / N, np.array([o[:2] for o in obs[-Truck.NTR:]]).ravel()]


class Car:
    @staticmethod
    def coeffs():
        import p_car_track as M
        D = M.DEGREE
        tau = np.array([0.0] + ca.collocation_points(D, "legendre"))
        C, Dend, Bq = np.zeros((D + 1, D + 1)), np.zeros(D + 1), np.zeros(D + 1)
        for j in range(D + 1):
            p = np.poly1d([1.0])
            for r in range(D + 1):
                if r != j:
                    p *= np.poly1d([1, -tau[r]]) / (tau[j] - tau[r])
            Dend[j] = p(1.0)
            dp = np.polyder(p)
            for r in range(D + 1):
                C[j, r] = dp(tau[r])
            Bq[j] = np.polyint(p)(1.0)
        return tau, C, Dend, Bq

    @staticmethod
    def types():
        import p_car_track as M
        tau, C, Dend, Bq = Car.coeffs()
        D = M.DEGREE
        def interval(z, p):
            X, U, Xn = z[:7], z[7:9], z[9 + 7 * D:16 + 7 * D]
            Xc, ds = [z[9 + 7 * j:16 + 7 * j] for j in range(D)], p[0]
            xe, f, g = Dend[0] * X, 1e-4 * ca.sumsqr(U), []
            for j in range(1, D + 1):
                xp = C[0, j] * X
                for r in range(D):
                    xp += C[r + 1, j] * Xc[r]
                dx, sdot = M.time_dynamics(Xc[j - 1], U, p[j])
                g.append(ds * (dx / sdot) - xp)
                xe += Dend[j] * Xc[j - 1]
                f += Bq[j] * (1 / sdot) * ds
            return f, ca.vertcat(*g, xe - Xn)
        return [block("car_int", 16 + 7 * D, 1 + D, interval),
                block("car_obs", 1, 1, lambda z, p: (None, (z[0] - p[0]) ** 2)),
                block("car_loop", 14, 0, lambda z, p: (None, z[:7] - z[7:]))]

    @staticmethod
    def model(N, seed):
        """The obstacles keep seed 0's places along the track, so that every instance has the same pattern; the side
        they stand on and the track's curvature come from the seed."""
        import p_car_track as M
        base = Car.base = getattr(Car, "base", None) or M.obstacles(0)
        rng = np.random.default_rng(1000 + seed)
        rng.uniform(-0.4, 0.4, 4)
        obs = [(b[0], b[1], rng.choice([-1, 1]) * 0.08, b[3]) for b in base]
        keep, M.obstacles = M.obstacles, lambda s: obs
        try:
            prob = M.build(N, seed)
        finally:
            M.obstacles = keep
        tau, D, kap, ds = Car.coeffs()[0], M.DEGREE, M.curvature_fn(seed), M.LAP / N
        per, inst, row = 9 + 7 * D, [], 0
        par = [ds] + [o[2] for o in obs]
        for k in range(N):
            b, rows, extra = k * per, [], []
            for j in range(1, D + 1):
                sj = (k + tau[j]) * ds
                rows += seq(row, 7); row += 7
                for i, (so, sl, _, _) in enumerate(obs):
                    if abs(sj - so) <= sl:
                        extra.append(("car_obs", [b + 9 + 7 * (j - 1)], [row], [1 + i])); row += 1
            rows += seq(row, 7); row += 7
            first = len(par)
            par += [float(kap((k + tau[j]) * ds)) for j in range(1, D + 1)]
            inst.append(("car_int", seq(b, per) + seq(b + per, 7), rows, [0] + seq(first, D)))
            inst += extra
        inst.append(("car_loop", seq(N * per, 7) + seq(0, 7), seq(row, 7), []))
        return prob, inst, np.array(par)


# bench_batch_planners.cpp has the same list of planners and of their blocks.
PLANNERS = {"car": Car, "quad": Quad, "drone": Drone, "truck": Truck}


def code(path):
    write_header(path, [t for p in PLANNERS.values() for t in p.types()], namespace="planners")


def data(path, name, N, count, first):
    """A file of named arrays; bench_batch_planners.cpp reads them."""
    planner = PLANNERS[name]
    types = {t.name: t for t in planner.types()}
    names, ref, worst, blobs = list(types), None, 0.0, []

    def put(key, arr):
        arr = np.ascontiguousarray(arr)
        integer = arr.dtype.kind == "i"
        arr = arr.astype(np.int32 if integer else np.float64)
        blobs.append(struct.pack("<i", len(key)) + key.encode() + (b"i" if integer else b"d") + struct.pack("<q", arr.size) + arr.tobytes())

    rng = np.random.default_rng(1)
    cols = {k: [] for k in ("lbx", "ubx", "x0", "lbg", "ubg", "p")}
    for s in range(first, first + count):
        prob, uses, par = planner.model(N, s)
        nv, ng = prob.x.shape[0], prob.g.shape[0]
        key = [(t, list(map(int, v)), list(map(int, r)), list(map(int, q))) for t, v, r, q in uses]
        kinds = [prob.lbx == prob.ubx, prob.lbg == prob.ubg] + [np.isfinite(v) for v in (prob.lbx, prob.ubx, prob.lbg, prob.ubg)]
        signature = (nv, ng, key, *[k.tobytes() for k in kinds])
        ref = ref or signature
        if signature != ref:
            raise ValueError(f"seed {s} has another structure than seed {first}")
        if s < first + 3:
            x = prob.x0 + 0.1 * rng.standard_normal(nv)
            f0, g0 = [np.array(v).ravel() for v in ca.Function("original", [prob.x], [prob.f, prob.g])(x)]
            f1, g1 = 0.0, np.zeros(ng)
            for t, v, r, q in uses:
                a, b = types[t].values(x[v], par[q])
                f1 += float(a)
                g1[r] = np.array(b).ravel()
            worst = max(worst, abs(f1 - f0[0]) / (1 + abs(f0[0])), np.max(np.abs(g1 - g0) / (1 + np.abs(g0))))
        for k, v in (("lbx", prob.lbx), ("ubx", prob.ubx), ("x0", prob.x0), ("lbg", prob.lbg), ("ubg", prob.ubg), ("p", par)):
            cols[k].append(v)
    if worst > 1e-11:
        raise ValueError(f"the blocks differ from the original problem by {worst:.1e}")
    nv, ng, uses = ref[:3]
    put("planner", np.frombuffer(name.encode(), dtype=np.uint8).astype(np.int32))
    put("dims", np.array([nv, ng, len(cols["p"][0]), count, len(names), len(uses), first, N]))
    put("inst_type", np.array([names.index(u[0]) for u in uses]))
    for j, k in ((1, "inst_var"), (2, "inst_row"), (3, "inst_par")):
        put(k, np.array([i for u in uses for i in u[j]], dtype=np.int32))
    for k, v in cols.items():
        a = np.stack(v)
        put(k, np.where(np.isinf(a), np.copysign(2e19, a), a))
    pathlib.Path(path).write_bytes(struct.pack("<i", len(blobs)) + b"".join(blobs))
    print(f"{name} N={N}: {nv} variables, {ng} rows, {len(uses)} blocks, {count} instances; difference to the original problem {worst:.1e}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "code":
        code(sys.argv[2])
    elif len(sys.argv) in (6, 7) and sys.argv[1] == "data":
        data(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]) if len(sys.argv) == 7 else 0)
    else:
        sys.exit(__doc__)
