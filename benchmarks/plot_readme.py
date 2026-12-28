"""Draws the charts of the main README: python benchmarks/plot_readme.py

Reads results/ampl_nlp/per_problem.csv and results/broad_20261227/times.csv, writes docs/images/*.svg in a light and a
dark version, and prints the numbers that the text quotes. Needs only the Python standard library.
"""
import argparse
import csv
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
# Nothing is painted in the page's colour, because GitHub has several dark backgrounds.
THEMES = {
    "light": dict(ink="#1f2328", muted="#59636e", grid="#1f23281f", axis="#1f232852",
                  smf="#257de0", other="#f47230", rival="#9aa2ab"),
    "dark": dict(ink="#f0f6fc", muted="#9198a1", grid="#f0f6fc1f", axis="#f0f6fc52",
                 smf="#338ced", other="#e76624", rival="#6d7682"),
}
WIDTH = 880


class Svg:
    def __init__(self, height, theme, title, description):
        self.c = theme
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
            f'height="{height}" role="img" aria-labelledby="t d" font-family="{FONT}">',
            f'<title id="t">{title}</title>', f'<desc id="d">{description}</desc>']

    def text(self, x, y, s, size=12, color="muted", anchor="start", weight=400, extra=""):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.c[color]}" '
                          f'text-anchor="{anchor}" font-weight="{weight}"{extra}>{s}</text>')

    def line(self, x1, y1, x2, y2, color="grid", width=1, extra=""):
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                          f'stroke="{self.c[color]}" stroke-width="{width}"{extra}/>')

    def bar(self, x, base, end, width, color):
        """A column from the baseline, with its far end rounded."""
        r = min(3, abs(end - base) / 2)
        s = 1 if end > base else -1
        self.parts.append(
            f'<path d="M{x:.1f} {base:.1f}V{end - s * r:.1f}Q{x:.1f} {end:.1f} {x + r:.1f} {end:.1f}'
            f'H{x + width - r:.1f}Q{x + width:.1f} {end:.1f} {x + width:.1f} {end - s * r:.1f}V{base:.1f}Z" '
            f'fill="{self.c[color]}"/>')

    def path(self, points, color, width):
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        self.parts.append(f'<path d="{d}" fill="none" stroke="{self.c[color]}" stroke-width="{width}" '
                          f'stroke-linejoin="round" stroke-linecap="round"/>')

    def dot(self, x, y, color):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{self.c[color]}"/>')

    def save(self, path):
        path.write_text("\n".join(self.parts + ["</svg>"]) + "\n", encoding="utf-8", newline="\n")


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


def draw_ipopt(data, theme, path):
    faster = sum(s > 1 for s, _, _ in data)
    twice = sum(s >= 2 for s, _, _ in data)
    title = f"IPOPT is faster with smf than with MA57 on {faster} of {len(data)} problems"
    height, left, right, top, bottom = 470, 46, 866, 84, 352
    svg = Svg(height, theme, title, f"Column chart of MA57's time divided by smf's time per problem, on a "
              f"logarithmic scale, from {data[0][0]:.0f} times faster to {1 / data[-1][0]:.1f} times slower.")
    low, high = math.log(0.6), math.log(100)

    def y(v):
        return bottom - (math.log(v) - low) / (high - low) * (bottom - top)

    svg.text(left - 32, 24, title, size=18, color="ink", weight=600)
    svg.text(left - 32, 45, "MA57's solve time ÷ smf's, 1 thread each, on the public AMPL-NLP benchmark problems "
             "that both solve. Core i9-12900K, log scale.", size=12.5)
    for v in (2, 5, 10, 20, 50, 100):
        svg.line(left, y(v), right, y(v))
        svg.text(left - 7, y(v) + 4, f"{v}×", anchor="end")
    pitch = (right - left) / len(data)
    width = pitch * 0.68
    for i, (s, problem, differs) in enumerate(data):
        x = left + pitch * i + (pitch - width) / 2
        svg.bar(x, y(1), y(s), width, "smf" if s > 1 else "other")
        cx = x + width / 2 + 4
        name = problem + ("*" if differs else "")
        svg.text(cx, bottom + 8, name, size=11, anchor="end",
                 extra=f' transform="rotate(-90 {cx:.1f} {bottom + 8:.1f})"')
    svg.line(left, y(1), right, y(1), color="axis", width=1.5)
    svg.text(left - 7, y(1) + 4, "1×", anchor="end", color="ink")
    first = left + (pitch + width) / 2
    svg.text(first + 6, y(data[0][0]) + 11, f"{data[0][0]:.0f}×", size=13, color="ink", weight=600)
    svg.text(right - 2 - pitch, y(data[-1][0]) + 5, f"MA57 faster: {1 / data[-1][0]:.1f}×", size=12, color="ink",
             anchor="end", weight=600)
    svg.text(right, y(50) + 35, f"{twice} of {len(data)}", size=30, color="ink", anchor="end", weight=600)
    svg.text(right, y(20) + 20, "problems at least twice as fast", size=13, anchor="end")
    svg.text(left - 32, height - 8, "* the two runs differ by more than 10% in iterations, so part of the ratio "
             "is not the linear solver's speed", size=11.5)
    svg.save(path)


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
LABEL_AT = {1: {"ma57": 1.45, "ma97": 3.3, "ma27": 2.4, "mumps": 3.1, "pardiso": 4.4, "ssids": 7.5},
            8: {"ma57": 1.42, "ma97": 1.22, "ma27": 2.7, "pardiso": 3.3, "mumps": 5, "ssids": 8}}


def draw_profile(table, threads, theme, path):
    ratios, total = profiles(table, threads)
    factors = [50 ** (i / 400) for i in range(401)]
    curves = {s: [share(ratios[s], f, total) for f in factors] for s in SOLVERS}
    assert all(curves["smf"][i] > curves[s][i] for s in SOLVERS if s != "smf" for i in range(len(factors)))
    title = "smf is accurate and close to the fastest solver more often than any other"
    height, left, right, top, bottom = 440 if threads > 1 else 410, 50, 862, 84, 356
    svg = Svg(height, theme, title, f"Line chart for {threads} thread{'s' * (threads > 1)}: the share of {total:,} systems that each "
              "solver solves accurately within a given factor of the fastest solver's time. smf is the highest "
              "curve at every factor.")
    svg.text(14, 24, title, size=18, color="ink", weight=600)
    svg.text(14, 45, f"Share of {total:,} linear systems (699 matrices) solved accurately within a time factor of the "
             f"fastest solver, {threads} thread{'s' * (threads > 1)}, Core i9-12900K.", size=12.5)

    def x(v):
        return left + math.log(v) / math.log(50) * (right - left)

    def y(v):
        return bottom - v * (bottom - top)

    for v in (0.25, 0.5, 0.75, 1):
        svg.line(left, y(v), right, y(v))
    for v in (0, 0.25, 0.5, 0.75, 1):
        svg.text(left - 7, y(v) + 4, f"{v:.0%}", anchor="end")
    svg.line(left, y(0), right, y(0), color="axis")
    for v in (1, 2, 3, 5, 10, 20, 50):
        svg.line(x(v), y(0), x(v), y(0) + 4, color="axis")
        svg.text(x(v), y(0) + 19, f"{v}×", anchor="middle")
    svg.text((left + right) / 2, y(0) + 40, "time ÷ the fastest solver's time on the same system (log scale)",
             anchor="middle")
    labels = {s: (x(f), y(share(ratios[s], f, total))) for s, f in LABEL_AT[threads].items()}
    for s in reversed(SOLVERS):
        piece = []
        for f, v in zip(factors, curves[s]):
            # The rivals' curves leave a gap where a name stands.
            if s != "smf" and any(abs(x(f) - cx) < 4 + 3.8 * len(SOLVERS[q]) and abs(y(v) - cy) < 9 for q, (cx, cy) in labels.items()):
                if len(piece) > 1:
                    svg.path(piece, "rival", 1.75)
                piece = []
            else:
                piece.append((x(f), y(v)))
        svg.path(piece, "smf" if s == "smf" else "rival", 3 if s == "smf" else 1.75)
    for s, (cx, cy) in labels.items():
        svg.text(cx, cy + 4, SOLVERS[s], anchor="middle")
    two = share(ratios["smf"], 2, total)
    svg.dot(x(2), y(two), "smf")
    svg.text(x(2) - 5, y(two) - 9, f"smf: {two:.0%} within 2×", size=13, color="ink", anchor="end", weight=600)
    if threads > 1:
        svg.text(14, height - 8, "MA27 and MA57 have no threads of their own: their 1-thread times count here.",
                 size=11.5)
    svg.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ampl", type=pathlib.Path, default=HERE / "results/ampl_nlp/per_problem.csv")
    parser.add_argument("--broad", type=pathlib.Path, default=HERE / "results/broad_20261227/times.csv")
    parser.add_argument("--out", type=pathlib.Path, default=HERE.parent / "docs/images")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = ipopt_speedups(args.ampl, "Core i9-12900K")
    for name, theme in THEMES.items():
        draw_ipopt(data, theme, args.out / f"ipopt-speedup-{name}.svg")
        for threads in (1, 8):
            draw_profile(args.broad, threads, theme, args.out / f"solver-profile-{threads}t-{name}.svg")
    print(f"IPOPT: {sum(s > 1 for s, _, _ in data)} of {len(data)} faster, {sum(s >= 2 for s, _, _ in data)} at "
          f"least twice; median {data[len(data) // 2][0]:.2f}")
    for threads in (1, 8):
        ratios, total = profiles(args.broad, threads)
        print(f"{threads} thread(s), {total} systems: fastest / within 2x / within 5x / accurate")
        for s in SOLVERS:
            print(f"  {SOLVERS[s]:8s}" + "".join(f"{share(ratios[s], f, total):8.1%}" for f in (1, 2, 5, math.inf)))


if __name__ == "__main__":
    main()
