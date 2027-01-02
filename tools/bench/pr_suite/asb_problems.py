"""The AeroSandbox problems of the pre-PR suite, each solved from many slightly changed starts by both versions of smf.

  asb_problems.py <out.jsonl> <workers> <base plugin> <head plugin> [problem=starts ...]

The three airfoils follow the studies of NeuralFoil and the other problems the examples and tutorials of AeroSandbox
(both MIT licensed). Start 0 is the guess of the example. Start k multiplies each value of the guess by a random factor
close to 1, the same for both versions. IPOPT runs with AeroSandbox's own options, so with fast_step_computation=yes.
Every solve has its own process, and the two versions of a start follow each other. Finished starts are not run again.
"""
import json
import multiprocessing as mp
import os
import sys
import tempfile

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "SMF_NUM_THREADS"):
    os.environ[_k] = "1"

import aerosandbox as asb  # noqa: E402
import aerosandbox.numpy as np  # noqa: E402
import neuralfoil as nf  # noqa: E402
import numpy as onp  # noqa: E402

CHANGE = {"flip": 1e-7, "climb": 1e-7}  # the trajectories react to the last digits already
DEFAULT_CHANGE = 1e-3


def airfoil(name):
    guess, o, seq = asb.KulfanAirfoil("naca0012"), asb.Opti(), name == "sequential"
    af = asb.KulfanAirfoil(
        name="Optimized",
        lower_weights=o.variable(init_guess=guess.lower_weights, lower_bound=-1, upper_bound=1 if seq else 0.25),
        upper_weights=o.variable(init_guess=guess.upper_weights, lower_bound=-1 if seq else -0.25, upper_bound=1),
        leading_edge_weight=o.variable(init_guess=guess.leading_edge_weight, lower_bound=-1, upper_bound=1),
        TE_thickness=guess.TE_thickness if seq else 0)
    alpha = o.variable(init_guess=5, lower_bound=-30, upper_bound=30)
    a = nf.get_aero_from_kulfan_parameters(kulfan_parameters=af.kulfan_parameters, alpha=alpha, Re=1e6, mach=0,
                                           model_size="small" if seq else "xlarge")
    if name == "highest_moment":
        o.subject_to([a["analysis_confidence"] > 0.80, a["CL"] == 0, af.local_thickness() > 0])
        o.maximize(a["CM"] * a["analysis_confidence"] ** 2)
        return o
    o.subject_to([a["analysis_confidence"] > 0.95, af.local_thickness() > 0])
    if name == "reflexed":
        x = np.linspace(0.9, 1, 11)
        o.subject_to([a["CM"] == 0, af.LE_radius() > 0.01, af.max_thickness() > 0.1,
                      af.local_thickness(x_over_c=x) > np.tand(10) * (1 - x)])
    o.maximize(a["CL"] / a["CD"])
    return o


def flip(n):
    """A quadcopter turns once about its pitch axis and ends 1 m further, in the least time."""
    o = asb.Opti()
    final_time = o.variable(init_guess=1, lower_bound=0)
    left = o.variable(init_guess=0.7, n_vars=n, lower_bound=0, upper_bound=1)
    right = o.variable(init_guess=0.6, n_vars=n, lower_bound=0, upper_bound=1)
    dyn = asb.DynamicsRigidBody2DBody(
        mass_props=asb.MassProperties(mass=0.1, Iyy=5e-4, Ixx=1, Izz=1),
        x_e=o.variable(init_guess=np.linspace(0, 1, n)), z_e=o.variable(init_guess=0, n_vars=n),
        u_b=o.variable(init_guess=0, n_vars=n), w_b=o.variable(init_guess=0, n_vars=n),
        theta=o.variable(init_guess=np.linspace(0, -2 * np.pi, n)), q=o.variable(init_guess=0, n_vars=n))
    dyn.add_force(Fz=-(left + right), axes="body")
    dyn.add_moment(My=(right - left) * 0.05, axes="body")
    dyn.add_gravity_force()
    dyn.constrain_derivatives(o, np.linspace(0, final_time, n))
    end = {"x_e": 1, "theta": np.radians(-360)}
    for name, values in dyn.state.items():
        o.subject_to([values[0] == 0, values[-1] == end.get(name, 0)])
    o.minimize(final_time)
    return o


def climb(n):
    """A light business jet climbs from sea level to 10 km in the least time."""
    mass, g, area, top = 6000.0, 9.81, 27.0, 10e3
    o = asb.Opti()
    final_time = o.variable(init_guess=600, lower_bound=10, upper_bound=7200)
    dyn = asb.DynamicsPointMass2DSpeedGamma(
        mass_props=asb.MassProperties(mass=mass),
        x_e=o.variable(init_guess=np.linspace(0, 80e3, n)), z_e=o.variable(init_guess=np.linspace(0, -top, n)),
        speed=o.variable(init_guess=150, n_vars=n, lower_bound=10, upper_bound=300),
        gamma=o.variable(init_guess=0.1, n_vars=n, lower_bound=-1, upper_bound=1),
        alpha_deg=o.variable(init_guess=2, n_vars=n, lower_bound=-2, upper_bound=10))
    air = asb.Atmosphere(altitude=dyn.altitude)
    q = 0.5 * air.density() * dyn.speed**2 * area
    cl = 0.09 * (dyn.alpha_deg + 2)
    lift, drag = q * cl, q * (0.022 + cl**2 / (np.pi * 0.8 * 9.5))
    dyn.add_force(Fx=-drag, Fz=-lift, axes="wind")
    dyn.add_force(Fx=20e3 * (air.density() / asb.Atmosphere(altitude=0).density()) ** 0.7, axes="body")
    dyn.add_gravity_force(g=g)
    dyn.constrain_derivatives(o, np.linspace(0, final_time, n))
    mach, load = dyn.speed / air.speed_of_sound(), lift / (mass * g)
    o.subject_to([dyn.x_e[0] == 0, dyn.altitude[0] == 0, dyn.speed[0] == 80, dyn.gamma[0] == 0,
                  dyn.altitude[-1] / top == 1, dyn.gamma[-1] == 0, q[-1] * 0.09 * 12 / (mass * g) >= 1, mach[-1] >= 0.6,
                  dyn.altitude / top >= 0, mach <= 0.72, load >= 0, load <= 2.5])
    o.minimize(final_time)
    return o


def glide():
    """Best speed of a sailplane against a headwind, with the drag from AeroBuildup."""
    wing, tail = asb.Airfoil("fx61163"), asb.Airfoil("naca0010")
    sections = lambda foil, *x: [asb.WingXSec(xyz_le=p, chord=c, airfoil=foil) for p, c in x]
    plane = asb.Airplane(
        wings=[asb.Wing(symmetric=True, xsecs=sections(wing, ([0, 0, 0], .95), ([.03, 4.5, .24], .8), ([.2, 7.5, .4], .4))),
               asb.Wing(symmetric=True, xsecs=sections(tail, ([4.1, 0, 1.2], .5), ([4.2, 1.3, 1.2], .3))),
               asb.Wing(xsecs=sections(tail, ([3.7, 0, 0], .9), ([4, 0, 1.2], .6)))],
        fuselages=[asb.Fuselage(xsecs=[asb.FuselageXSec(xyz_c=[x, 0, -.1], radius=r) for x, r in
                                       ((-2, 0), (-1.8, .15), (-1.2, .3), (-.4, .35), (.4, .3), (1.5, .14), (4.6, .08))])])
    weight, o = 350 * 9.81, asb.Opti()
    speed = o.variable(init_guess=35, lower_bound=3, upper_bound=100)
    alpha = o.variable(init_guess=0, lower_bound=-6, upper_bound=8)
    aero = asb.AeroBuildup(plane, asb.OperatingPoint(asb.Atmosphere(altitude=500), velocity=speed, alpha_deg=alpha)).run()
    s = aero["D"] / weight
    c = np.sqrt(1 - s**2)
    o.subject_to(aero["L"] / weight == c)
    o.maximize((speed * c - 10) / (speed * s))
    return o


def simpleac():
    """A small sizing problem: the wing and the cruise point that burn the least fuel."""
    o = asb.Opti()
    v = lambda guess: o.variable(init_guess=guess, log_transform=True)
    AR, S, V, W, CL, Wf, Vfuse = v(10), v(10), v(100), v(10000), v(0.5), v(3000), v(0.1)
    g, rho, mu, W0, rho_f, ult, tau, reach = 9.81, 1.23, 1.775e-5, 6250, 817, 3.3, 0.12, 1000e3
    Re = rho * V * np.sqrt(S / AR) / mu
    CD = Vfuse**(2 / 3) * 0.1 / S + 1.17 * 2.075 * 0.074 / Re**0.2 + CL**2 / (np.pi * AR * 0.92)
    surface = 60 * S
    structure = 12e-5 / tau * ult * AR**1.5 * np.sqrt((W0 + Vfuse * g * rho_f) * W * S)
    wing_tank = 0.03 * S**1.5 / np.sqrt(AR) * tau
    o.subject_to([W >= W0 + surface + structure + Wf, W0 + surface + structure + 0.5 * Wf <= 0.5 * rho * S * CL * V**2,
                  W <= 0.5 * rho * S * 2 * 25**2, Wf >= 0.6 / 3600 * reach / V * 0.5 * rho * V**2 * S * CD,
                  Wf / (g * rho_f) <= wing_tank + Vfuse])
    o.minimize(Wf)
    return o


def build(name):
    kind, _, size = name.rpartition("_")
    if kind in ("flip", "climb"):
        return {"flip": flip, "climb": climb}[kind](int(size))
    return {"glide": glide, "simpleac": simpleac}.get(name, lambda: airfoil(name))()


def solve(job):
    name, start, arm, plugin = job
    o = MODELS[name]
    log = tempfile.TemporaryFile()
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    if start:
        x = onp.array(o.value(o.x, o.initial())).ravel()
        size = CHANGE.get(name.rpartition("_")[0], DEFAULT_CHANGE)
        o.set_initial(o.x, x * (1 + onp.random.default_rng(start).uniform(-size, size, x.size)))
    r = dict(part="asb1", problem=name, rep=start, arm=arm)
    try:
        o.solve(options={"ipopt.linear_solver": "ma97", "ipopt.hsllib": plugin, "print_time": True}, verbose=False,
                behavior_on_failure="return_last", max_iter=1000, max_runtime=120)
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {e}"[:300]
    try:
        s = o.stats()
        own = s["t_proc_total"] - sum(t for k, t in s.items() if k.startswith("t_proc_nlp_"))
        r.update(ok=bool(s["success"]), status=s["return_status"], iters=s["iter_count"], t=own, obj=float(o.debug.value(o.f)))
    except Exception as e:
        r.update(ok=False, status=r.get("error", repr(e)), iters=None, t=None, obj=None)
    return r


if __name__ == "__main__":
    out, workers, base, head = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    plan = {n: int(k) for n, k in (x.split("=") for x in sys.argv[5:])}
    done = set()
    if os.path.exists(out):
        done = {(r["problem"], r["rep"], r["arm"]) for r in map(json.loads, open(out))}
    MODELS = {n: build(n) for n in plan}
    print("models:", ", ".join(f"{n} {int(o.nx)}x{int(o.ng)}" for n, o in MODELS.items()), flush=True)
    jobs = [(n, s, a, p) for n in sorted(plan, key=lambda n: -int(MODELS[n].nx)) for s in range(plan[n])
            for a, p in ((("base", base), ("head", head)) if s % 2 == 0 else (("head", head), ("base", base))) if (n, s, a) not in done]
    with mp.get_context("fork").Pool(workers, maxtasksperchild=1) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(solve, jobs, chunksize=1):
            f.write(json.dumps(r) + "\n")
            f.flush()
