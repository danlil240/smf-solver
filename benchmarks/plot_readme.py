"""Draws the charts of the main README: python benchmarks/plot_readme.py

Reads results/ampl_nlp/*.csv and results/broad_20261230/times.csv, prints the numbers that the text quotes, and
writes docs/images/*.svg in a light and a dark version. The drawing needs Spectra (pip install "spectra-plot>=0.10")
and a Vulkan driver. With --numbers-only it stops after the numbers and needs only the Python standard library.
"""
import argparse
import csv
import math
import os
import pathlib
import statistics

HERE = pathlib.Path(__file__).resolve().parent
# Nothing is painted in the page's colour, because GitHub has several dark backgrounds.
THEMES = {
    "light": dict(ink="#1f2328", muted="#59636e", grid="#1f23281f", axis="#1f232852",
                  smf="#257de0", other="#f47230", rival="#9aa2ab"),
    "dark": dict(ink="#f0f6fc", muted="#9198a1", grid="#f0f6fc1f", axis="#f0f6fc52",
                 smf="#338ced", other="#e76624", rival="#6d7682"),
}
WIDTH = 880


def rgba(code):
    return tuple(int(code[i:i + 2], 16) / 255 for i in range(1, len(code), 2))


class Chart:
    """One plot with fixed margins. Texts are placed in pixels of the picture; x and y turn data into such pixels."""

    def __init__(self, theme, height, left, right, top, bottom, xlim, ylim, xlog=False, ylog=False):
        os.environ.setdefault("SPECTRA_DISPLAY", "inline")  # no windows
        import spectra
        self.theme, self.colors = theme, THEMES[theme]
        self.left, self.right, self.top, self.bottom = left, WIDTH - right, top, height - bottom
        self.xlim, self.ylim, self.xlog, self.ylog = xlim, ylim, xlog, ylog
        self.fig = spectra.figure(width=WIDTH, height=height, show=False)
        self.fig.set(constrained_layout=False, margin_left=left, margin_right=right, margin_top=top,
                     margin_bottom=bottom)
        self.ax = self.fig.subplot(1, 1, 1)
        self.ax.set_xlim(*xlim)
        self.ax.set_ylim(*ylim)
        if xlog:
            self.ax.set_xscale("log")
        if ylog:
            self.ax.set_yscale("log")
        self.ax.legend(False)
        self.ax.set(border=False, grid=False, minor_grid=False, tick_color=self.color("muted"),
                    label_color=self.color("muted"), tick_size=self.font(12), label_size=self.font(12))

    def color(self, name):
        return rgba(self.colors[name])

    @staticmethod
    def font(size):
        return size / 0.8267  # Spectra writes a text into an SVG at 0.8267 of the size asked for

    @staticmethod
    def _to(v, limits, log):
        low, high = limits
        return math.log(v / low) / math.log(high / low) if log else (v - low) / (high - low)

    @staticmethod
    def _from(t, limits, log):
        low, high = limits
        return low * (high / low) ** t if log else low + t * (high - low)

    def x(self, v):
        return self.left + self._to(v, self.xlim, self.xlog) * (self.right - self.left)

    def y(self, v):
        return self.bottom - self._to(v, self.ylim, self.ylog) * (self.bottom - self.top)

    def text(self, x, y, s, color="muted", size=12, ha="left", bold=False, rotation=0):
        """y is the middle of the text."""
        self.ax.text(self._from((x - self.left) / (self.right - self.left), self.xlim, self.xlog),
                     self._from((self.bottom - y) / (self.bottom - self.top), self.ylim, self.ylog), s,
                     color=self.color(color), fontsize=self.font(size), ha=ha, va="center", clip=False, bold=bold,
                     rotation=rotation)

    def line(self, xs, ys, color, width):
        self.ax.line(xs, ys).set(color=self.color(color), width=max(width - 1, 0.01))  # comes out 1 px wider

    def save(self, path):
        self.fig.savefig(str(path), theme=self.theme, transparent=True, embed_font=True)


def ipopt_speedups(table, machine):
    """(speedup, problem, iteration counts differ by more than 10%) where MA57 and smf on one thread both solve."""
    runs = {}
    for r in csv.DictReader(open(table, encoding="utf-8")):
        if r["machine"] == machine:
            runs.setdefault(r["problem"], {})[r["linear_solver"]] = r
    out = []
    for problem, by_solver in runs.items():
        a, b = by_solver["MA57 (BLAS 1 thread)"], by_solver["smf 1 thread"]
        if a["solved"] == b["solved"] == "yes":
            i, j = int(a["iterations"]), int(b["iterations"])
            out.append((float(a["wall_s"]) / float(b["wall_s"]), problem, max(i, j) > 1.1 * min(i, j)))
    return sorted(out, reverse=True)


def geomean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def draw_ipopt(data, theme, path):
    faster = sum(s > 1 for s, _, _ in data)
    average = geomean([s for s, _, _ in data])
    c = Chart(theme, 470, 46, 14, 84, 118, (0, len(data)), (0.3, 100), ylog=True)
    pitch = c.x(1) - c.x(0)
    for v in (0.5, 2, 5, 10, 20, 50, 100):
        c.line([0, len(data)], [v, v], "grid", 1)
    c.ax.set_bar_mode("overlay")
    for color, wins in (("smf", True), ("other", False)):
        some = [i for i, d in enumerate(data) if (d[0] > 1) == wins]
        c.ax.bar([i + 0.5 for i in some], [data[i][0] for i in some], width=0.68, bottom=1, fill_alpha=1, edge_width=0,
                 corner_radius=3).set_color(*c.color(color))
    c.line([0, len(data)], [1, 1], "axis", 1.5)
    c.text(14, 18, f"IPOPT is faster with smf than with MA57 on {faster} of {len(data)} problems", "ink", 18, bold=True)
    c.text(14, 41, "MA57's solve time ÷ smf's, 1 thread each, on the public AMPL-NLP benchmark problems that both solve. "
           "Core i9-12900K, log scale.", size=12.5)
    for i, (_, problem, differs) in enumerate(data):
        c.text(c.x(i + 0.5), c.bottom + 8, problem + ("*" if differs else ""), size=10.5, ha="right", rotation=90)
    c.text(c.x(0.84) + 6, c.y(data[0][0]) + 7, f"{data[0][0]:.0f}×", "ink", 13, bold=True)
    c.text(c.right - 2 - pitch, c.y(data[-1][0]) + 1, f"MA57 faster: {1 / data[-1][0]:.1f}×", "ink", 12, "right", True)
    c.text(c.right, c.y(50) + 25, f"{average:.1f}× faster", "ink", 34, "right", True)
    c.text(c.right, c.y(20) + 16, "on average (geometric mean)", size=13, ha="right")
    c.text(14, 458, "* the two runs differ by more than 10% in iterations, so part of the ratio is not the linear "
           "solver's speed", size=11.5)
    c.ax.set_xticks([])
    ticks = (0.5, 1, 2, 5, 10, 20, 50, 100)
    c.ax.set_yticks(ticks, [f"{v}×" for v in ticks])
    c.ax.set(tick_length=0)
    c.save(path)


SOLVERS = {"smf": "smf", "ma57": "MA57", "ma97": "MA97", "ma27": "MA27", "mumps": "MUMPS", "pardiso": "PARDISO",
           "ssids": "SSIDS"}


def profiles(table, threads):
    """For each solver the sorted ratios of its time to the fastest accurate time; no entry where it was not accurate."""
    rows = list(csv.DictReader(open(table, encoding="utf-8")))
    ratios = {s: [] for s in SOLVERS}
    for r in rows:
        times = {}
        for s in [*SOLVERS, "cholmod"]:
            try:
                times[s] = float(r[f"{s}_{threads}t"])
            except ValueError:
                pass  # no accurate answer, or CHOLMOD on an indefinite matrix
        for s in SOLVERS:
            if s in times:
                ratios[s].append(times[s] / min(times.values()))
    return {s: sorted(v) for s, v in ratios.items()}, len(rows)


def share(ratios, factor, total):
    return sum(r <= factor for r in ratios) / total


def slowdowns(table, threads, min_unknowns=0, solvers=tuple(SOLVERS)):
    """Each rival's time / smf's time with the same number of threads: geometric mean where both are accurate, count."""
    ratios = {s: [] for s in solvers if s != "smf" and not (threads > 1 and s in ("ma27", "ma57"))}  # these have none
    for r in csv.DictReader(open(table, encoding="utf-8")):
        for s in ratios:
            try:
                ratio = float(r[f"{s}_{threads}t"]) / float(r[f"smf_{threads}t"])
            except ValueError:
                continue  # one of the two gave no accurate answer
            if int(r["n"]) >= min_unknowns:
                ratios[s].append(ratio)
    return {s: (geomean(v), len(v)) for s, v in ratios.items()}


def factor(v):
    return f"{v:.0f}" if v >= 9.95 else f"{v:.1f}"


def draw_bars(times, heading, notes, theme, path):
    """Time relative to smf per solver, a bar for 1 and one for 8 threads. times: thread count -> solver -> factor."""
    every = [v for by_solver in times.values() for v in by_solver.values()]
    names = ["smf", *sorted(times[1], key=times[1].get)]
    bottom = 50 + 17 * len(notes)
    c = Chart(theme, 334 + bottom, 14, 14, 92, bottom, (0, len(names)), (0, 1.09 * max(every)))
    c.ax.set_bar_mode("overlay")
    for threads, shift, alpha in ((1, -0.205, 0.5), (8, 0.205, 1)):
        for i, s in enumerate(names):
            v = 1 if s == "smf" else times[threads].get(s)
            if v is None:
                continue
            x = i + 0.5 + (shift if s == "smf" or s in times[8] else 0)
            c.ax.bar([x], [v], width=0.37, fill_alpha=alpha, edge_width=0, corner_radius=3).set_color(
                *c.color("smf" if s == "smf" else "rival"))
            c.text(c.x(x), c.y(v) - 12, "1×" if s == "smf" else f"{factor(v)}×", "ink", 15, "center", True)
            c.text(c.x(x), c.bottom + 11, f"{threads} thread{'s' * (threads > 1)}", size=10.5, ha="center")
    c.line([0, len(names)], [0, 0], "axis", 1.5)
    for i, s in enumerate(names):
        c.text(c.x(i + 0.5), c.bottom + 31, SOLVERS[s], "ink", 15, "center", True)
    c.text(14, 18, heading[0], "ink", 18, bold=True)
    for i, line in enumerate(heading[1:]):
        c.text(14, 41 + 18 * i, line, size=12.5)
    for i, line in enumerate(notes):
        c.text(14, c.bottom + 54 + 17 * i, line, size=11.5)
    c.ax.set_xticks([])
    c.ax.set_yticks([])
    c.ax.set(tick_length=0)
    c.save(path)


def draw_solvers(table, theme, path):
    times = {threads: {s: v for s, (v, _) in slowdowns(table, threads).items()} for threads in (1, 8)}
    every = [v for by_solver in times.values() for v in by_solver.values()]
    large = [v for threads in (1, 8) for v, _ in slowdowns(table, threads, 10000).values()]
    draw_bars(times, (
        f"Other solvers take {factor(min(every))} to {factor(max(every))} times as long as smf on average",
        "Time to analyse, factorize and solve, relative to smf with the same number of threads. All 699 matrices of",
        "the benchmark, Core i9-12900K. Lower is better."), (
        "Geometric means over the systems that both solve accurately. MA57 and MA27 have no threads of their own.",
        f"On matrices with 10,000 or more unknowns: {factor(min(large))} to {factor(max(large))} times."), theme, path)


def ipopt_slowdowns(table):
    """(solver, threads) -> [(IPOPT's time with it / with smf on as many threads, problem)] where both solve, and the
    problems that only smf solves."""
    runs = {}
    for r in csv.DictReader(open(table, encoding="utf-8")):
        runs.setdefault((r["linear_solver"], int(r["threads"])), {})[r["problem"]] = (
            float(r["wall_s"]) if r["solved"] == "yes" else None)
    out = {}
    for (s, threads), times in runs.items():
        if s != "smf":
            smf = runs["smf", threads]
            out[s, threads] = (sorted((t / smf[p], p) for p, t in times.items() if t and smf[p]),
                               [p for p, t in times.items() if smf[p] and not t])
    return out


def draw_ipopt_solvers(data, theme, path):
    times = {1: {}, 8: {}}
    for (s, threads), (ratios, _) in data.items():
        times[threads][s] = geomean([v for v, _ in ratios])
    every = [v for by_solver in times.values() for v in by_solver.values()]
    without = [geomean([v for v, p in data["mumps", threads][0] if p != "dtoc2"]) for threads in (1, 8)]
    missed = {s: [len(data[s, threads][1]) for threads in (1, 8) if (s, threads) in data]
              for s in sorted(times[1], key=times[1].get)}
    draw_bars(times, (
        f"IPOPT takes {factor(min(every))} to {factor(max(every))} times as long with other solvers as with smf",
        "Average time of a whole IPOPT run, relative to smf with the same number of threads. 45 problems of the public",
        "AMPL-NLP benchmark, Core i9-12900K. MUMPS is the solver most IPOPT packages use. Lower is better."), (
        "Geometric means over the problems that both solve. MA57 and MA27 have no threads of their own.",
        f"One problem, dtoc2, is extreme for MUMPS. Without it MUMPS is at {factor(without[0])}× and "
        f"{factor(without[1])}×.",
        "Problems that only smf of the two solves within 1 hour and 13 GB (1 / 8 threads): " + ", ".join(
            f"{SOLVERS[s]} {' / '.join(map(str, n))}" for s, n in missed.items()) + "."), theme, path)


# Where each rival's name sits on its curve: time factor per thread count. Chosen by eye for these times; look at the
# charts again when the times change.
LABEL_AT = {1: {"ma57": 1.5, "ma97": 3, "ma27": 2.5, "mumps": 3.3, "pardiso": 4.7, "ssids": 8.5},
            8: {"ma57": 1.6, "ma97": 1.45, "ma27": 2.8, "pardiso": 3.6, "mumps": 5.6, "ssids": 9}}


def draw_profile(table, threads, theme, path):
    ratios, total = profiles(table, threads)
    factors = [50 ** (i / 400) for i in range(401)]
    curves = {s: [100 * share(ratios[s], f, total) for f in factors] for s in SOLVERS}
    assert all(curves["smf"][i] > curves[s][i] for s in SOLVERS if s != "smf" for i in range(len(factors)))
    note = threads > 1  # a line under the axis needs room
    c = Chart(theme, 440 if note else 410, 50, 18, 84, 84 if note else 54, (1, 50), (0, 100), xlog=True)
    for v in (0, 25, 50, 75, 100):
        c.line([1, 50], [v, v], "grid" if v else "axis", 1)
    labels = {s: (c.x(f), c.y(100 * share(ratios[s], f, total))) for s, f in LABEL_AT[threads].items()}

    def covered(f, v):
        """The rivals' curves leave a gap where a name stands."""
        return any(abs(c.x(f) - x) < 4 + 3.8 * len(SOLVERS[s]) and abs(c.y(v) - y) < 9
                   for s, (x, y) in labels.items())

    for s in reversed(SOLVERS):
        if s == "smf":
            c.line(factors, curves[s], "smf", 3)
        else:
            c.line(factors, [math.nan if covered(f, v) else v for f, v in zip(factors, curves[s])], "rival", 1.75)
    for s, (x, y) in labels.items():
        c.text(x, y, SOLVERS[s], ha="center")
    two = 100 * share(ratios["smf"], 2, total)
    dot = c.ax.scatter([2], [two])
    dot.set_color(*c.color("smf"))
    dot.set_marker_size(11)
    c.text(c.x(2) - 5, c.y(two) - 13, f"smf: {two:.0f}% within 2×", "ink", 13, "right", True)
    c.text(14, 18, "smf is accurate and close to the fastest solver more often than any other", "ink", 18, bold=True)
    c.text(14, 41, f"Share of {total:,} linear systems (699 matrices) solved accurately within a time factor of the "
           f"fastest solver, {threads} thread{'s' * (threads > 1)}, Core i9-12900K.", size=12.5)
    if note:
        c.text(14, 428, "MA27 and MA57 have no threads of their own: their 1-thread times count here.", size=11.5)
    ticks = (1, 2, 3, 5, 10, 20, 50)
    c.ax.set_xticks(ticks, [f"{v}×" for v in ticks])
    c.ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    c.ax.set_xlabel("time ÷ the fastest solver's time on the same system (log scale)")
    c.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ampl", type=pathlib.Path, default=HERE / "results/ampl_nlp/per_problem.csv")
    parser.add_argument("--ampl-all", type=pathlib.Path, default=HERE / "results/ampl_nlp/all_solvers.csv")
    parser.add_argument("--broad", type=pathlib.Path, default=HERE / "results/broad_20261230/times.csv")
    parser.add_argument("--out", type=pathlib.Path, default=HERE.parent / "docs/images")
    parser.add_argument("--numbers-only", action="store_true", help="print the numbers and draw nothing")
    args = parser.parse_args()
    data = ipopt_speedups(args.ampl, "Core i9-12900K")
    print(f"IPOPT: {sum(s > 1 for s, _, _ in data)} of {len(data)} faster, {sum(s >= 2 for s, _, _ in data)} at "
          f"least twice; geometric mean {geomean([s for s, _, _ in data]):.2f}, median {data[len(data) // 2][0]:.2f}")
    solvers = ipopt_slowdowns(args.ampl_all)
    print("IPOPT's time / with smf: mean, without the largest ratio, median, problems, smf faster on, only smf solves")
    for (s, threads), (ratios, missed) in sorted(solvers.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        v = [x for x, _ in ratios]
        print(f"  {SOLVERS[s]:8s}{threads} thread(s) {geomean(v):6.2f}{geomean(v[:-1]):6.2f}{statistics.median(v):6.2f}"
              f"{len(v):4d}{sum(x > 1 for x in v):4d}  {', '.join(missed) or '-'}")
    for threads in (1, 8):
        ratios, total = profiles(args.broad, threads)
        print(f"{threads} thread(s), {total} systems: fastest / within 2x / within 5x / accurate")
        for s in SOLVERS:
            print(f"  {SOLVERS[s]:8s}" + "".join(f"{share(ratios[s], f, total):8.1%}" for f in (1, 2, 5, math.inf)))
    for threads in (1, 8):
        for n in (0, 10000):
            print(f"time / smf's, {threads} thread(s), {n} or more unknowns: " + ", ".join(
                f"{SOLVERS[s]} {v:.2f} ({k})" for s, (v, k) in slowdowns(args.broad, threads, n).items()))
        v, k = slowdowns(args.broad, threads, solvers=("cholmod",))["cholmod"]
        print(f"CHOLMOD on positive definite matrices, {threads} thread(s): {v:.2f} ({k})")
    if args.numbers_only:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        draw_solvers(args.broad, theme, args.out / f"solver-times-{theme}.svg")
        draw_ipopt_solvers(solvers, theme, args.out / f"ipopt-solvers-{theme}.svg")
        draw_ipopt(data, theme, args.out / f"ipopt-speedup-{theme}.svg")
        for threads in (1, 8):
            draw_profile(args.broad, threads, theme, args.out / f"solver-profile-{threads}t-{theme}.svg")


if __name__ == "__main__":
    main()
