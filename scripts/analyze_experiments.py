"""Summarize main experiments and bootstrap whole closure trajectories."""

import argparse
import csv
from fractions import Fraction
import json
from math import floor, isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from road_percolation.simulation import mean_curve, threshold_candidates
from run_experiments import sha256, write_csv


def read_runs(path, slug, scenario, manifest):
    qs = manifest["q_requested"]
    repetitions = manifest["repetitions"]
    m0 = manifest["districts"][slug]["edges"]
    count_by_q = {q: floor(Fraction(str(q)) * m0) for q in qs}
    if sha256(path) != manifest["tables"][path.name]["sha256"]:
        raise ValueError(f"{path}: checksum differs from run manifest")
    trajectories = {}
    parameters = {}
    total_length = manifest["districts"][slug]["total_length_m"]
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            run_id = int(row["run"])
            requested = float(row["q_requested"])
            count = count_by_q[requested]
            values = {key: float(row[key]) for key in ("q", "s1", "s2", "removed_length_fraction", "removed_length_m")}
            center = (
                tuple(float(row[key]) for key in ("center_x_m", "center_y_m"))
                if scenario == "local"
                else (row["center_x_m"], row["center_y_m"])
            )
            center_valid = all(isfinite(value) for value in center) if scenario == "local" else center == ("", "")
            seed = int(row["seed"])
            run_parameters = (seed, center)
            if (
                row["district"] != slug or row["scenario"] != scenario
                or int(row["removed_edges"]) != count or values["q"] != count / m0
                or not all(isfinite(value) for value in values.values())
                or not 0 <= values["s2"] <= values["s1"] <= 1
                or not 0 <= values["removed_length_fraction"] <= 1
                or not isclose(values["removed_length_m"], values["removed_length_fraction"] * total_length, abs_tol=1e-9)
                or not center_valid or parameters.setdefault(run_id, run_parameters) != run_parameters
            ):
                raise ValueError(f"{path}: invalid experiment row for run {run_id}, q={requested}")
            run = trajectories.setdefault(run_id, {})
            if requested in run:
                raise ValueError(f"{path}: duplicate q={requested} in run {run_id}")
            run[requested] = dict(values, q_requested=requested)
    if set(trajectories) != set(range(1, repetitions + 1)):
        raise ValueError(f"{path}: missing or unexpected repetitions")
    for run_id, run in trajectories.items():
        if set(run) != set(qs):
            raise ValueError(f"{path}: incomplete q grid in run {run_id}")
        if any(
            run[b]["s1"] > run[a]["s1"] or run[b]["removed_length_m"] < run[a]["removed_length_m"]
            for a, b in zip(qs, qs[1:])
        ):
            raise ValueError(f"{path}: non-nested trajectory in run {run_id}")
    return [[trajectories[run_id][q] for q in qs] for run_id in sorted(trajectories)]


def bootstrap(curves, samples, rng):
    summary = mean_curve(curves)
    candidates = threshold_candidates(summary)
    q = np.array([row["q"] for row in summary])
    n = len(curves)

    # Each weight counts how many times a whole trajectory was selected.
    counts = rng.multinomial(n, np.full(n, 1 / n), size=samples)
    for metric in ("s1", "s2"):
        values = np.array([[row[metric] for row in run] for run in curves])
        boot_means = (counts @ values) / n
        constant = np.all(values == values[0], axis=0)
        boot_means[:, constant] = values[0, constant]
        lower, upper = np.quantile(boot_means, [0.025, 0.975], axis=0)
        for row, low, high in zip(summary, lower, upper):
            row[f"{metric}_lower_95"] = low
            row[f"{metric}_upper_95"] = high

    peaks = np.isclose(boot_means, boot_means.max(axis=1, keepdims=True), rtol=1e-9, atol=1e-12)
    first = q[peaks.argmax(axis=1)]
    last = q[len(q) - 1 - peaks[:, ::-1].argmax(axis=1)]
    low = np.quantile(first, 0.025, method="lower")
    high = np.quantile(last, 0.975, method="higher")
    q_levels = sorted(set(q))
    boundary_rate = float(np.mean(peaks[:, 0] | peaks[:, -1]))
    tied_rate = float(np.mean(first != last))
    threshold = {
        "q_star_min": candidates[0],
        "q_star_max": candidates[-1],
        "q_star_candidates": " ".join(map(str, candidates)),
        "mean_s2_peak": max(row["mean_s2"] for row in summary),
        "q_star_lower_95": low,
        "q_star_upper_95": high,
        "tied_maximum": len(candidates) > 1,
        "boundary_maximum": candidates[0] == q[0] or candidates[-1] == q[-1],
        "bootstrap_boundary_fraction": boundary_rate,
        "bootstrap_tied_fraction": tied_rate,
        "unstable": q_levels.index(high) - q_levels.index(low) > 2 or boundary_rate >= 0.05 or tied_rate >= 0.05,
        "repetitions": n,
        "bootstrap_samples": samples,
    }
    return summary, threshold


def plot_curves(path, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    districts = dict.fromkeys(district for district, _, _ in results)
    fig, axes = plt.subplots(len(districts), 2, squeeze=False, sharex=True, sharey=True,
                             figsize=(11, 3.6 * len(districts)), layout="constrained")
    for (district, scenario, rows), ax in zip(results, axes.flat, strict=True):
        q = [row["q"] for row in rows]
        for metric, color in (("s1", "#225682"), ("s2", "#ad4e20")):
            ax.plot(q, [row[f"mean_{metric}"] for row in rows], color=color, label=metric.upper())
            ax.fill_between(q, [row[f"{metric}_lower_95"] for row in rows],
                            [row[f"{metric}_upper_95"] for row in rows], color=color, alpha=0.22, linewidth=0)
        scenario_name = {"random": "случайные", "local": "локальные"}[scenario]
        ax.set_title(f"{district} · {scenario_name}")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.supxlabel("Фактическая доля закрытых участков q")
    fig.supylabel("Доля исходных вершин")
    fig.suptitle("Средние S1 и S2 и поточечные 95% бутстрэп-интервалы")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def analyze(reports, samples, seed):
    tables = reports / "tables"
    manifest = json.loads((tables / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["mode"] != "main":
        raise ValueError("Expected a main experiment manifest")
    rng = np.random.default_rng(seed)
    results, thresholds = [], []
    districts = manifest["config"]["districts"]
    scenarios = manifest["config"]["experiment"]["scenarios"]
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=reports) as work:
        staging = Path(work)
        for district in districts:
            slug = district["slug"]
            for scenario in scenarios:
                curves = read_runs(tables / f"runs_{slug}_{scenario}.csv", slug, scenario, manifest)
                summary, threshold = bootstrap(curves, samples, rng)
                write_csv(staging / f"summary_{slug}_{scenario}.csv",
                          [dict(district=slug, scenario=scenario, **row) for row in summary])
                thresholds.append(dict(district=slug, scenario=scenario, bootstrap_seed=seed, **threshold))
                results.append((district["name"], scenario, summary))
        write_csv(staging / "thresholds.csv", thresholds)
        plot_curves(staging / "connectivity_curves.png", results)
        for path in sorted(staging.glob("*.csv")):
            path.replace(tables / path.name)
        (staging / "connectivity_curves.png").replace(figures / "connectivity_curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261126)
    args = parser.parse_args()
    if args.bootstrap_samples < 2 or args.bootstrap_seed < 0:
        parser.error("bootstrap needs at least two samples and a nonnegative seed")
    analyze(args.reports_dir, args.bootstrap_samples, args.bootstrap_seed)


if __name__ == "__main__":
    main()
