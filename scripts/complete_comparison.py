"""T14: сравнение районов на едином снимке T13, длины и контроль положения центра."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import zipfile

import networkx as nx
import numpy as np

from analyze_experiments import read_runs
from compare_districts import comparison_rows, states_by_length
from plot_closure_maps import restore_experiment
from road_percolation.comparison import bootstrap_trajectories, length_curve, redundancy_metrics
from road_percolation.road_graphml import load_road_graphml
from road_percolation.simulation import curve, local_order
from run_experiments import load_snapshot, sha256, write_csv


NAMES = {"khamovniki": "Хамовники", "basmanny": "Басманный"}
SCENARIOS = {"random": "Случайные", "local": "Локальные"}
BASES = {"edges": "Доля закрытых участков", "length": "Лимит доли закрытой длины"}
SAMPLES = 2000
BOOTSTRAP_SEED = 20261214
TIE_SEED = 20261214


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def unpack_snapshot(snapshot, archive=Path("reports/t13_snapshot/inputs_and_runs.zip")):
    archive = Path(archive)
    if sha256(archive) != archive.with_name("archive.sha256").read_text().split()[0]:
        raise ValueError("Изменился архив T13")
    with zipfile.ZipFile(archive) as source:
        hashes = json.loads(source.read("archive_manifest.json"))
        for name in source.namelist():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Недопустимый путь в архиве")
        from hashlib import sha256 as digest
        for name, expected in hashes.items():
            if digest(source.read(name)).hexdigest() != expected:
                raise ValueError(f"Изменился файл архива: {name}")
        if not snapshot.exists():
            source.extractall(snapshot)
    for name, expected in hashes.items():
        if sha256(snapshot / name) != expected:
            raise ValueError(f"Локальный снимок отличается от архива: {name}")
    return archive


def calculate(snapshot, output, archive=Path("reports/t13_snapshot/inputs_and_runs.zip")):
    archive = unpack_snapshot(snapshot, archive)
    tables = snapshot / "tables"
    manifest = json.loads((tables / "run_manifest.json").read_text())
    budgets = manifest["q_requested"]
    groups, baseline, graphs, polygons = {}, {}, {}, {}
    topology, length_runs, controlled, gap_checks = [], [], [], []
    source_hashes = {}
    write_csv(output / "comparison.csv", list(comparison_rows(tables)))
    for district in manifest["config"]["districts"]:
        slug = district["slug"]
        graph, polygon, info = load_snapshot(snapshot / "data", district)
        for key in ("graph_sha256", "boundary_sha256", "metadata_sha256"):
            if info[key] != manifest["districts"][slug][key]:
                raise ValueError(f"{slug}: снимок не соответствует манифесту")
        graphs[slug], polygons[slug] = graph, polygon
        baseline[slug] = redundancy_metrics(graph)["initial_s1"]
        metadata = json.loads((snapshot / "data/processed" / f"{slug}_metadata.json").read_text())
        all_path = snapshot / "data/processed" / f"{slug}_all_edges.graphml"
        if sha256(all_path) != metadata["graphs"]["all_edges"]["sha256"]:
            raise ValueError("Изменился вариант ALL_EDGES")
        variants = {"MAIN": graph, "ALL_EDGES": load_road_graphml(all_path)}
        for variant, network in variants.items():
            if set(network) != set(graph):
                raise ValueError("MAIN и ALL_EDGES должны содержать одни вершины")
            largest = max(nx.connected_components(network), key=len)
            for scope, selected in (("all", network), ("largest_component", network.subgraph(largest))):
                topology.append(dict(district=slug, variant=variant, scope=scope, **redundancy_metrics(selected)))
        source_hashes[slug] = {**info, "all_edges_sha256": sha256(all_path)}
        for scenario in SCENARIOS:
            path = tables / f"runs_{slug}_{scenario}.csv"
            trajectories = read_runs(path, slug, scenario, manifest)
            records = read_csv(path)
            summary = read_csv(tables / f"summary_{slug}_{scenario}.csv")
            if len(summary) != len(budgets):
                raise ValueError("Неполная сводка T13")
            for i, row in enumerate(summary):
                if float(row["q_requested"]) != budgets[i]:
                    raise ValueError("Разная сетка сводки и манифеста")
                for metric in ("s1", "s2"):
                    if not np.isclose(np.mean([c[i][metric] for c in trajectories]),
                                      float(row[f"mean_{metric}"]), rtol=1e-12, atol=1e-12):
                        raise ValueError("Средние T13 не соответствуют траекториям")
            groups["edges", slug, scenario] = trajectories
            precise, coarse_gaps = [], []
            for run_id, trajectory in enumerate(trajectories, 1):
                original = sorted((r for r in records if int(r["run"]) == run_id),
                                  key=lambda r: float(r["q_requested"]))
                order, center, _ = restore_experiment(graph, polygon, original, scenario)
                selected = list(length_curve(graph, order, budgets))
                precise.append(selected)
                coarse_gaps.extend(r["length_fraction_gap"] for r in states_by_length(trajectory, budgets))
                for row in selected:
                    length_runs.append(dict(district=slug, scenario=scenario, run=run_id,
                                            seed=int(original[0]["seed"]), **row))
                if scenario == "local":
                    fixed_order = local_order(graph, center, TIE_SEED)
                    for row in curve(graph, fixed_order, [0.0, 0.2, 0.5, 1.0]):
                        controlled.append(dict(district=slug, run=run_id, original_seed=int(original[0]["seed"]),
                                               tie_seed=TIE_SEED, center_x_m=center[0], center_y_m=center[1], **row))
            groups["length", slug, scenario] = precise
            gap_checks.append(dict(district=slug, scenario=scenario,
                                   coarse_max_gap=max(coarse_gaps),
                                   exact_max_gap=max(r["length_fraction_gap"] for run in precise for r in run),
                                   exact_mean_gap=np.mean([r["length_fraction_gap"] for run in precise for r in run])))
            print(f"Проверены 100 опытов: {slug}/{scenario}", flush=True)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    summaries, boots, means = [], {}, {}
    width = len(budgets)
    for key, trajectories in groups.items():
        basis, district, scenario = key
        values = np.array([[row[metric] for metric in ("s1", "s2") for row in run]
                           for run in trajectories])
        boot = bootstrap_trajectories(values, SAMPLES, rng)
        boots[key], means[key] = boot, values.mean(axis=0)
        lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
        for i, budget in enumerate(budgets):
            states = [run[i] for run in trajectories]
            gap = [r.get("length_fraction_gap", 0.0) for r in states]
            summaries.append(dict(
                basis=basis, district=district, scenario=scenario, budget=budget,
                repetitions=len(trajectories), mean_q=np.mean([r["q"] for r in states]),
                mean_closed_length_fraction=np.mean([r["removed_length_fraction"] for r in states]),
                mean_length_gap=np.mean(gap), max_length_gap=max(gap),
                mean_s1=means[key][i], s1_lower_95=lower[i], s1_upper_95=upper[i],
                mean_s2=means[key][width + i], s2_lower_95=lower[width + i], s2_upper_95=upper[width + i],
                s1_relative_to_initial=means[key][i] / baseline[district]))
    differences = []
    for basis in BASES:
        comparisons = [(f"local_minus_random_{d}", (basis, d, "local"), (basis, d, "random")) for d in NAMES]
        comparisons += [(f"khamovniki_minus_basmanny_{s}", (basis, "khamovniki", s),
                         (basis, "basmanny", s)) for s in SCENARIOS]
        for name, left, right in comparisons:
            # Группы имеют разные seeds; номер опыта не создаёт пары наблюдений.
            boot = boots[left] - boots[right]
            lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
            difference = means[left] - means[right]
            normalized_boot = boots[left][:, :width] / baseline[left[1]] - boots[right][:, :width] / baseline[right[1]]
            norm_low, norm_high = np.quantile(normalized_boot, [0.025, 0.975], axis=0)
            for i, budget in enumerate(budgets):
                differences.append(dict(
                    basis=basis, contrast=name, budget=budget,
                    mean_s1_difference=difference[i], s1_lower_95=lower[i], s1_upper_95=upper[i],
                    mean_s2_difference=difference[width + i], s2_lower_95=lower[width + i], s2_upper_95=upper[width + i],
                    normalized_s1_difference=means[left][i] / baseline[left[1]] - means[right][i] / baseline[right[1]],
                    normalized_lower_95=norm_low[i], normalized_upper_95=norm_high[i]))
    variation = []
    for district in NAMES:
        for budget in (0.2, 0.5):
            selected = [r for r in controlled if r["district"] == district and r["q_requested"] == budget]
            values = np.array([r["s1"] for r in selected])
            worst, best = min(selected, key=lambda r: (r["s1"], r["run"])), max(selected, key=lambda r: (r["s1"], -r["run"]))
            variation.append(dict(district=district, q_requested=budget, centers=len(values), tie_seed=TIE_SEED,
                                  min_s1=values.min(), p05_s1=np.quantile(values, 0.05), median_s1=np.median(values),
                                  p95_s1=np.quantile(values, 0.95), max_s1=values.max(),
                                  worst_run=worst["run"], best_run=best["run"]))
    for name, rows in (("summary_curves", summaries), ("comparison_length", [r for r in summaries if r["basis"] == "length"]),
                       ("comparison_length_runs", length_runs), ("differences", differences),
                       ("network_structure", topology), ("length_grid_check", gap_checks),
                       ("local_center_control", controlled), ("local_center_variation", variation)):
        write_csv(output / f"{name}.csv", rows)
    plot_results(output, summaries, differences, controlled, graphs, polygons)
    provenance = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(), archive_sha256=sha256(archive),
        input_run_manifest_sha256=sha256(tables / "run_manifest.json"), snapshot="T13, OSM 14.12.2026",
        graphs=source_hashes, bootstrap_samples=SAMPLES, bootstrap_seed=BOOTSTRAP_SEED,
        bootstrap="independent resampling of whole trajectories; pointwise percentile intervals",
        length_rule="last whole edge prefix not exceeding length budget; all individual edges inspected",
        center_control="original 100 centers; fixed tie seed for every center within each district",
        git_commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
        code_sha256={str(p): sha256(p) for p in (Path(__file__), Path("src/road_percolation/comparison.py"),
                                               Path("src/road_percolation/simulation.py"), Path("scripts/plot_closure_maps.py"))},
        files={p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()})
    (output / "analysis_manifest.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")


def plot_results(output, summaries, differences, controlled, graphs, polygons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    colors = {"random": "#2864a6", "local": "#d67b22"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True, sharey=True)
    for i, district in enumerate(NAMES):
        for j, basis in enumerate(BASES):
            ax = axes[i, j]
            for scenario in SCENARIOS:
                rows = [r for r in summaries if (r["basis"], r["district"], r["scenario"]) == (basis, district, scenario)]
                x = [r["budget"] for r in rows]
                for metric, style in (("s1", "-"), ("s2", "--")):
                    ax.plot(x, [r[f"mean_{metric}"] for r in rows], style, color=colors[scenario],
                            label=f"{SCENARIOS[scenario]} · {metric.upper()}")
                    if metric == "s1":
                        ax.fill_between(x, [r["s1_lower_95"] for r in rows], [r["s1_upper_95"] for r in rows],
                                        color=colors[scenario], alpha=0.16, linewidth=0)
            ax.set(title=f"{NAMES[district]} · {'участки' if basis == 'edges' else 'длина дорог'}",
                   xlabel=BASES[basis], ylabel="Доля исходных точек", xlim=(0, 1), ylim=(0, 1))
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Сравнение сценариев при двух способах считать перекрытия", fontsize=15)
    fig.supxlabel("Снимок OSM 14.12.2026 · 100 опытов на случай · полосы: поточечные 95% интервалы средней S1", fontsize=9)
    fig.savefig(output / "comparison_curves.png", dpi=190)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True)
    for i, basis in enumerate(BASES):
        for j, (prefix, labels) in enumerate((("local_minus_random_", NAMES), ("khamovniki_minus_basmanny_", SCENARIOS))):
            ax = axes[i, j]
            for label, title in labels.items():
                rows = [r for r in differences if r["basis"] == basis and r["contrast"] == prefix + label]
                x = [r["budget"] for r in rows]
                line, = ax.plot(x, [r["mean_s1_difference"] for r in rows], label=title)
                ax.fill_between(x, [r["s1_lower_95"] for r in rows], [r["s1_upper_95"] for r in rows],
                                color=line.get_color(), alpha=0.17, linewidth=0)
            ax.axhline(0, color="#555555", lw=0.8)
            ax.set(title="Локальные минус случайные" if j == 0 else "Хамовники минус Басманный",
                   xlabel=BASES[basis], ylabel="Разница средней S1", xlim=(0, 1))
            ax.legend(fontsize=9)
            ax.grid(alpha=0.2)
    fig.suptitle("Знак различия зависит от доли перекрытий и способа их подсчёта", fontsize=15)
    fig.supxlabel("Поточечные 95% бутстрэп-интервалы · группы ресэмплируются независимо · исследовательское сравнение", fontsize=9)
    fig.savefig(output / "differences.png", dpi=190)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    for ax, district in zip(axes, NAMES, strict=True):
        graph, polygon = graphs[district], polygons[district]
        parts = polygon.geoms if polygon.geom_type == "MultiPolygon" else [polygon]
        for part in parts:
            ax.plot(*part.exterior.xy, color="#87909a", lw=0.8)
        lines = [list(data["geometry"].coords) for _, _, data in graph.edges(data=True)]
        ax.add_collection(LineCollection(lines, colors="#d5dbe0", linewidths=0.6))
        rows = [r for r in controlled if r["district"] == district and r["q_requested"] == 0.2]
        dots = ax.scatter([r["center_x_m"] for r in rows], [r["center_y_m"] for r in rows],
                          c=[r["s1"] for r in rows], cmap="viridis", vmin=0, vmax=1,
                          s=28, edgecolor="white", linewidth=0.35, zorder=3)
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(NAMES[district], fontsize=13)
    fig.colorbar(dots, ax=axes, shrink=0.7, label="S1 после закрытия 20% участков")
    fig.suptitle("Влияет ли место локального перекрытия?", fontsize=16)
    fig.supxlabel("Меняется только центр; очередь при равных расстояниях одинакова.\n"
                  "100 центров на район · EPSG:32637 · © OpenStreetMap contributors · openstreetmap.org/copyright", fontsize=9)
    fig.savefig(output / "local_centers.png", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("cache/t14-inputs"))
    parser.add_argument("--output", type=Path, default=Path("reports/t14_comparison"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Чтобы не заменить результаты, выберите новый каталог: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staging = Path(temporary) / "comparison"
        staging.mkdir()
        calculate(args.snapshot, staging)
        staging.rename(args.output)


if __name__ == "__main__":
    main()
