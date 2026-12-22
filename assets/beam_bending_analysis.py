"""Three-point bending analysis — Mechanics of Solids.

Run: python beam_bending_analysis.py Capstone_Data.csv specimens.csv --output results
Requires NumPy and Matplotlib for the command-line analysis.
"""

import argparse
import csv
from math import pi
from pathlib import Path

import numpy as np


def solve_AMOI(shape, params):
    """Return I in m^4 for dimensions in meters.

    rod: [radius]; circle: [diameter].
    prism: [loaded height, base]; rectangle: [base, loaded height].
    ibeam (strong axis), ibeam_strong, and ibeam_weak: [flange width, total height,
    flange thickness, web thickness] in the web-vertical reference pose.
    """
    shape = shape.strip().lower()
    if shape == "rod":
        (radius,) = params
        return pi * radius**4 / 4
    if shape == "circle":
        (diameter,) = params
        return pi * diameter**4 / 64
    if shape in ("prism", "rectangle"):
        # Normalize the input dimension order for rectangular cross sections.
        height, base = params if shape == "prism" else params[::-1]
        return base * height**3 / 12
    if shape not in ("ibeam", "ibeam_strong", "ibeam_weak"):
        raise ValueError(f"Unsupported cross section: {shape}")

    width, height, flange, web = params
    clear_web = height - 2 * flange
    if shape == "ibeam_weak":
        return (clear_web * web**3 + 2 * flange * width**3) / 12

    # The web is centered on the neutral axis. Shift each flange to it.
    offset = (height - flange) / 2
    return web * clear_web**3 / 12 + 2 * (
        width * flange**3 / 12 + width * flange * offset**2
    )


def fit_slope(x, y):
    """Return the least-squares slope of y versus x with a free intercept."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or x.size < 2 or np.ptp(x) == 0:
        raise ValueError("Fit requires paired vectors and distinct x values.")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Fit inputs must be finite.")
    return float(np.polyfit(x, y, 1)[0])


def calculate_modulus(slope, I, L):
    """Return E in Pa from stiffness in N/m, I in m^4 and span in m."""
    return slope * L**3 / (48 * I)


def read_capstone(path):
    """Read paired headers such as Position (m) L1.1 / Force (N) L1.1."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        headers = [field.strip() for field in next(reader, [])]
        body = list(reader)
    runs = {}
    for force_col, header in enumerate(headers):
        if not header.startswith("Force (N) "):
            continue
        run = header.removeprefix("Force (N) ").strip()
        position_header = f"Position (m) {run}"
        if position_header not in headers:
            raise ValueError(f"Missing {position_header!r} column.")
        position_col = headers.index(position_header)
        pairs = []
        for row in body:
            try:
                pair = (float(row[position_col]), float(row[force_col]))
            except (ValueError, IndexError):
                continue  # Unequal trial lengths leave trailing blank cells.
            if np.isfinite(pair).all():
                pairs.append(pair)
        if len(pairs) < 2:
            raise ValueError(f"{run}: fewer than two numeric pairs.")
        runs[run] = np.asarray(pairs).T
    if not runs:
        raise ValueError("No named Capstone force/position column pairs found.")
    return runs


def analyze_trial(position, force, low, high):
    """Fit the loading branch from low to high fractions of peak force."""
    peak = int(np.argmax(force))
    loading = slice(0, peak + 1)
    position, force = position[loading], force[loading]
    mask = (force >= low * force[-1]) & (force <= high * force[-1])
    x, y = position[mask], force[mask]
    slope = fit_slope(x, y)
    if slope <= 0:
        raise ValueError("Expected positive stiffness. Check displacement sign.")
    intercept = np.mean(y) - slope * np.mean(x)
    residual = y - (slope * x + intercept)
    total = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - np.sum(residual**2) / total if total > 0 else np.nan
    return slope, -intercept / slope, r_squared


def analyze(data_path, specimens_path, output, low, high, exclusions):
    """Write trial and condition summaries and one plot per test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = read_capstone(data_path)
    with specimens_path.open(newline="", encoding="utf-8-sig") as stream:
        specimens = list(csv.DictReader(stream))

    output.mkdir(parents=True, exist_ok=True)
    figures, trial_rows, summary_rows, steel = {}, [], [], []
    excluded = set()

    for specimen in specimens:
        prefix = specimen["prefix"]
        tests = specimen["tests"].split()
        label = specimen["label"]
        span = float(specimen["span_mm"]) / 1000
        dims = [float(value) / 1000 for value in specimen["dimensions_mm"].split()]
        inertia = solve_AMOI(specimen["shape"], dims)
        slopes, moduli, curves = [], [], []

        for name, (position, force) in sorted(runs.items()):
            if name.split(".", 1)[0] != prefix:
                continue
            run_id = name.split()[0]
            if run_id in exclusions:
                excluded.add(run_id)
                continue
            try:
                stiffness, zero, fit_r2 = analyze_trial(position, force, low, high)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
            modulus = calculate_modulus(stiffness, inertia, span)
            slopes.append(stiffness / 1000)
            moduli.append(modulus / 1e9)
            curves.append(((position - zero) * 1000, force))
            trial_rows.append([name, label, span * 1000, inertia * 1e12,
                               slopes[-1], moduli[-1], fit_r2])
            if "1" in tests:
                steel.append((span**3 / (48 * inertia), 1 / stiffness))

        if not curves:
            raise ValueError(f"No included runs matched {prefix!r}.")
        n = len(curves)
        summary_rows.append([
            label, n, span * 1000, inertia * 1e12, np.mean(slopes),
            np.std(slopes, ddof=1) if n > 1 else "", np.mean(moduli),
            np.std(moduli, ddof=1) if n > 1 else "",
        ])
        for test in tests:
            if test not in figures:
                figures[test] = plt.subplots(figsize=(8, 5))
            _, axis = figures[test]
            line, = axis.plot(*curves[0], label=label)
            for displacement, force in curves[1:]:
                axis.plot(displacement, force, color=line.get_color(), alpha=0.45)

    if exclusions - excluded:
        raise ValueError(f"Unmatched exclusions: {sorted(exclusions - excluded)}")

    for name, header, rows in (
        ("trial_results.csv", ["run", "condition", "L_mm", "I_mm4",
         "k_N_per_mm", "E_GPa", "fit_R2"], trial_rows),
        ("condition_summary.csv", ["condition", "n", "L_mm", "I_mm4",
         "mean_k_N_per_mm", "sd_k_N_per_mm", "mean_E_GPa", "sd_E_GPa"], summary_rows),
    ):
        with (output / name).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    for test, (figure, axis) in figures.items():
        axis.set(xlabel="Shifted crosshead displacement (mm)", ylabel="Force (N)",
                 title=f"Test {test}: Force vs. displacement")
        axis.legend()
        axis.grid(alpha=0.25)
        figure.savefig(output / f"test_{test}.png", dpi=300, bbox_inches="tight")
        plt.close(figure)

    # Constant added compliance appears as the intercept of this regression.
    if steel:
        x, compliance = np.asarray(steel).T
        if np.unique(x).size >= 3:
            slope, offset = np.polyfit(x, compliance, 1)
            fitted = slope * x + offset
            total = np.sum((compliance - np.mean(compliance)) ** 2)
            r2 = 1 - np.sum((compliance - fitted) ** 2) / total if total else np.nan
            if slope > 0 and offset >= 0:
                print(f"Steel compliance fit: E={1 / slope / 1e9:.3f} GPa, "
                      f"C={offset:.4e} m/N, R²={r2:.4f}")
            else:
                print("Steel compliance fit has a nonphysical slope or intercept.")
            figure, axis = plt.subplots(figsize=(7, 4.5))
            axis.scatter(x / 1000, compliance * 1e9, label="Steel trials")
            order = np.argsort(x)
            axis.plot(x[order] / 1000, fitted[order] * 1e9, label="Linear fit")
            axis.set(xlabel="L³/(48I) (10³/m)", ylabel="Measured compliance (nm/N)")
            axis.legend()
            axis.grid(alpha=0.25)
            figure.savefig(output / "steel_compliance.png", dpi=300, bbox_inches="tight")
            plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capstone_csv", type=Path)
    parser.add_argument("specimens_csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--low", type=float, default=0.40)
    parser.add_argument("--high", type=float, default=0.95)
    parser.add_argument("--exclude", action="append", default=[], metavar="RUN")
    args = parser.parse_args()
    if not 0 <= args.low < args.high < 1:
        parser.error("require 0 <= low < high < 1")
    analyze(args.capstone_csv, args.specimens_csv, args.output,
            args.low, args.high, set(args.exclude))
