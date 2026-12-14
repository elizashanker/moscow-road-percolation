"""Сравнить отдельную серию Арбата и Марьина с серией от 14 декабря."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_experiments import read_runs
from complete_comparison import read_csv, unpack_snapshot
from plot_closure_maps import restore_experiment
from road_percolation.comparison import length_curve, redundancy_metrics
from road_percolation.road_graphml import load_road_graphml
from road_percolation.road_graphs import _road_lines, to_undirected
from run_experiments import load_snapshot, sha256, write_csv


NAMES = {"khamovniki": "Хамовники", "basmanny": "Басманный",
         "arbat": "Арбат", "maryino": "Марьино"}
SCENARIOS = {"random": "Случайные", "local": "Локальные"}


def separated_opposite_pairs(graph, directed):
    raw = directed.copy()
    for edge, attrs, geometry, _ in _road_lines(raw):
        attrs.update(geometry=geometry, source_edges=[edge])
    physical, _ = to_undirected(raw)
    owners = {tuple(segment): (u, v, k)
              for u, v, k, attrs in graph.edges(keys=True, data=True)
              for segment in attrs["source_edges"]}
    return sum(len({owners[tuple(segment)] for segment in attrs["source_edges"]
                    if tuple(segment) in owners}) > 1 for _, _, attrs in physical.edges(data=True))


def collect(root, label, common, curves, thresholds, topology, length_rows):
    tables = root / "tables"
    manifest = json.loads((tables / "run_manifest.json").read_text())
    experiment = manifest["config"]["experiment"]
    if (manifest["repetitions"], experiment["q_step"], experiment["master_seed"]) != common:
        raise ValueError(f"{root}: параметры серий различаются")
    for row in read_csv(tables / "thresholds.csv"):
        if int(row["bootstrap_samples"]) != 2000:
            raise ValueError("Ожидалось 2000 бутстрэп-выборок")
        thresholds.append(dict(series=label, **row))
    for district in manifest["config"]["districts"]:
        slug = district["slug"]
        graph, polygon, info = load_snapshot(root / "data", district)
        if any(info[key] != manifest["districts"][slug][key]
               for key in ("boundary_sha256", "graph_sha256", "metadata_sha256")):
            raise ValueError(f"{slug}: снимок не соответствует манифесту")
        meta = json.loads((root / "data/processed" / f"{slug}_metadata.json").read_text())
        directed_path = root / "data/raw" / f"{slug}_directed.graphml"
        all_path = root / "data/processed" / f"{slug}_all_edges.graphml"
        for path, key in [(directed_path, "directed"), (all_path, "all_edges")]:
            if sha256(path) != meta["graphs"][key]["sha256"]:
                raise ValueError(f"Изменился исходный файл {path}")
        all_edges = load_road_graphml(all_path)
        if set(all_edges) != set(graph):
            raise ValueError(f"{slug}: MAIN и ALL_EDGES должны сохранять одни вершины")
        topology.append(dict(series=label, district=slug,
                             length_m=info["total_length_m"],
                             component_sizes=" ".join(map(str, info["component_sizes"])),
                             excluded_boundary_edges=all_edges.number_of_edges() - graph.number_of_edges(),
                             separated_opposite_pairs=separated_opposite_pairs(
                                 graph, load_road_graphml(directed_path)),
                             **redundancy_metrics(graph)))
        for scenario in SCENARIOS:
            curves.extend(dict(series=label, **row)
                          for row in read_csv(tables / f"summary_{slug}_{scenario}.csv"))
            if label == "основная":
                continue
            path = tables / f"runs_{slug}_{scenario}.csv"
            read_runs(path, slug, scenario, manifest)
            by_run, by_budget = defaultdict(list), defaultdict(list)
            for record in read_csv(path):
                by_run[int(record["run"])].append(record)
            for records in by_run.values():
                records.sort(key=lambda row: float(row["q_requested"]))
                order, _, _ = restore_experiment(graph, polygon, records, scenario)
                for row in length_curve(graph, order, manifest["q_requested"]):
                    by_budget[row["budget"]].append(row)
            for budget, rows in by_budget.items():
                length_rows.append(dict(series=label, district=slug, scenario=scenario, budget=budget,
                                        mean_achieved_length_fraction=mean(r["achieved_length_fraction"]
                                                                           for r in rows),
                                        max_length_gap=max(r["length_fraction_gap"] for r in rows),
                                        mean_s1=mean(r["s1"] for r in rows),
                                        mean_s2=mean(r["s2"] for r in rows)))


def plot(path, rows, x_field, xlabel, intervals=False):
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharex=True)
    colors = ("#00748c", "#b25323", "#4b814f", "#90529c")
    for column, (scenario, title) in enumerate(SCENARIOS.items()):
        for index, metric in enumerate(("s1", "s2")):
            ax = axes[index, column]
            ax.set(title=title, ylabel=metric.upper(), xlabel=xlabel if index else "")
            for (slug, name), color in zip(NAMES.items(), colors, strict=True):
                selected = [r for r in rows if (r["district"], r["scenario"]) == (slug, scenario)]
                x = [float(r[x_field]) for r in selected]
                y = [float(r[f"mean_{metric}"]) for r in selected]
                ax.plot(x, y, label=name, color=color)
                if intervals:
                    low = [float(r[f"{metric}_lower_95"]) for r in selected]
                    high = [float(r[f"{metric}_upper_95"]) for r in selected]
                    ax.fill_between(x, low, high, color=color, alpha=0.13)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--core-archive", type=Path, default=Path("reports/t13_snapshot/inputs_and_runs.zip"))
    parser.add_argument("--core-comparison", type=Path, default=Path("reports/t14_comparison"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curves, thresholds, topology, lengths = [], [], [], []
    with TemporaryDirectory() as directory:
        root = Path(directory) / "t13"
        unpack_snapshot(root, args.core_archive)
        for snapshot, label in [(root, "основная"), (args.extension, "расширение")]:
            collect(snapshot, label, (100, 0.02, 20261118), curves, thresholds, topology, lengths)
    for row in read_csv(args.core_comparison / "summary_curves.csv"):
        if row["basis"] == "length":
            lengths.append(dict(series="основная", district=row["district"], scenario=row["scenario"],
                                budget=float(row["budget"]),
                                mean_achieved_length_fraction=row["mean_closed_length_fraction"],
                                max_length_gap=row["max_length_gap"], mean_s1=row["mean_s1"], mean_s2=row["mean_s2"]))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in [("network_structure", topology), ("thresholds_four", thresholds),
                       ("curves_four", curves), ("length_four", lengths)]:
        write_csv(args.output / f"{name}.csv", rows)
    plot(args.output / "curves_four.png", curves, "q", "Фактическая доля закрытых участков", True)
    plot(args.output / "length_four.png", lengths, "budget", "Лимит доли закрытой длины")


if __name__ == "__main__":
    main()
