"""Draws the charts of the main README: python benchmarks/plot_readme.py

Reads results/ampl_nlp/per_problem.csv and results/broad_20261230/times.csv, prints the shares that the text quotes,
and writes docs/images/*.svg in a light and a dark version. The drawing needs Spectra (pip install "spectra-plot>=0.10")
and a Vulkan driver, the numbers only the Python standard library.
"""
import argparse
import csv
import math
import os
import pathlib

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


def ipopt_speedups(table, machine, threads):
    """(speedup, problem, iteration counts differ by more than 10%) where MA57 and smf both solve. MA57 has 1 thread."""
    runs = {}
    for r in csv.DictReader(open(table, encoding="utf-8")):
        if r["machine"] == machine:
            runs.setdefault(r["problem"], {})[r["linear_solver"]] = r
    out = []
    for problem, by_solver in runs.items():
        a, b = by_solver["MA57 (BLAS 1 thread)"], by_solver[f"smf {threads} thread{'s' * (threads > 1)}"]
        if a["solved"] == b["solved"] == "yes":
            i, j = int(a["iterations"]), int(b["iterations"])
            out.append((float(a["wall_s"]) / float(b["wall_s"]), problem, max(i, j) > 1.1 * min(i, j)))
    return sorted(out, reverse=True)


def geomean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def draw_ipopt(data, data8, theme, path):
    faster = sum(s > 1 for s, _, _ in data)
    c = Chart(theme, 470, 46, 14, 84, 118, (0, len(data)), (0.6, 100), ylog=True)
    pitch = c.x(1) - c.x(0)
    for v in (2, 5, 10, 20, 50, 100):
        c.line([0, len(data)], [v, v], "grid", 1)
    c.ax.set_bar_mode("overlay")
    for color, wins in (("smf", True), ("other", False)):
        some = [i for i, d in enumerate(data) if (d[0] > 1) == wins]
        c.ax.bar([i + 0.5 for i in some], [data[i][0] for i in some], width=0.68, bottom=1, fill_alpha=1, edge_width=0,
                 corner_radius=3).set_color(*c.color(color))
    c.line([0, len(data)], [1, 1], "axis", 1.5)
    c.text(14, 18, f"IPOPT is faster with smf than with MA57 on {faster} of {len(data)} problems", "ink", 18, bold=True)
    c.text(14, 41, "Bars: MA57's solve time ÷ smf's, 1 thread each, on the public AMPL-NLP benchmark problems that both "
           "solve. Core i9-12900K, log scale.", size=12.5)
    for i, (_, problem, differs) in enumerate(data):
        c.text(c.x(i + 0.5), c.bottom + 8, problem + ("*" if differs else ""), size=10.5, ha="right", rotation=90)
    c.text(c.x(0.84) + 6, c.y(data[0][0]) + 7, f"{data[0][0]:.0f}×", "ink", 13, bold=True)
    c.text(c.right - 2 - pitch, c.y(data[-1][0]) + 1, f"MA57 faster: {1 / data[-1][0]:.1f}×", "ink", 12, "right", True)
    for x, some, threads in ((c.right - 225, data, "1 thread"), (c.right, data8, "8 threads")):
        c.text(x, c.y(50) + 16, f"{geomean([s for s, _, _ in some]):.1f}× faster", "ink", 30, "right", True)
        c.text(x, c.y(50) + 38, f"on average with {threads}", "ink", 13, "right")
    c.text(c.right, c.y(20) + 20, "Geometric means. MA57 has no threads of its own and always runs on 1.", size=11.5,
           ha="right")
    c.text(14, 458, "* the two runs differ by more than 10% in iterations, so part of the ratio is not the linear "
           "solver's speed", size=11.5)
    c.ax.set_xticks([])
    ticks = (1, 2, 5, 10, 20, 50, 100)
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
    parser.add_argument("--broad", type=pathlib.Path, default=HERE / "results/broad_20261230/times.csv")
    parser.add_argument("--out", type=pathlib.Path, default=HERE.parent / "docs/images")
    args = parser.parse_args()
    data, data8 = (ipopt_speedups(args.ampl, "Core i9-12900K", threads) for threads in (1, 8))
    for threads, some in ((1, data), (8, data8)):
        print(f"IPOPT, {threads} thread(s): {sum(s > 1 for s, _, _ in some)} of {len(some)} faster, "
              f"{sum(s >= 2 for s, _, _ in some)} at least twice; geometric mean "
              f"{geomean([s for s, _, _ in some]):.2f}, median {some[len(some) // 2][0]:.2f}")
    for threads in (1, 8):
        ratios, total = profiles(args.broad, threads)
        print(f"{threads} thread(s), {total} systems: fastest / within 2x / within 5x / accurate")
        for s in SOLVERS:
            print(f"  {SOLVERS[s]:8s}" + "".join(f"{share(ratios[s], f, total):8.1%}" for f in (1, 2, 5, math.inf)))
    args.out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        draw_ipopt(data, data8, theme, args.out / f"ipopt-speedup-{theme}.svg")
        for threads in (1, 8):
            draw_profile(args.broad, threads, theme, args.out / f"solver-profile-{threads}t-{theme}.svg")


if __name__ == "__main__":
    main()
