"""T15: парное сравнение MAIN, возврата граничных участков и внешних объездов."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from math import isclose
from pathlib import Path
import platform
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
import tomllib

import networkx as nx
import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, box

from analyze_experiments import read_runs
from complete_comparison import unpack_snapshot
from plot_closure_maps import restore_experiment
from road_percolation.boundary import expanded_curve, internal_component_sizes
from road_percolation.buffer_network import build_buffer_network
from road_percolation.comparison import bootstrap_trajectories
from road_percolation.road_graphml import load_road_graphml
from road_percolation.road_graphs import _project_geometry
from road_percolation.simulation import edge_ids
from run_experiments import load_snapshot, sha256, write_csv
from complete_comparison import read_csv


NAMES = {"khamovniki": "Хамовники", "basmanny": "Басманный"}
SCENARIOS = {"random": "случайные", "local": "локальные"}
MODELS = {"main": "Только MAIN", "boundary_return": "Возврат граничных участков", "buffer": "Внешние объезды 500 м"}
SAMPLES, SEED = 2000, 20261215


def verify_boundary_return(main, all_edges, expanded, mapping):
    """Возвращаемые граничные связи должны оставаться доступными при любых закрытиях MAIN."""
    always_open = expanded.copy()
    always_open.remove_edges_from(segment for group in mapping.values() for segment in group)
    restored = []
    for u, v, key in edge_ids(all_edges):
        if main.has_edge(u, v, key):
            continue
        if not nx.has_path(always_open, u, v):
            raise ValueError("В расширенной модели потерялся доступный граничный участок")
        restored.append((u, v, key))
    return restored


def detour_example(main, all_edges, expanded, mapping, candidates, polygon):
    # Иллюстрация среди случаев с внешним выигрышем; не оценка среднего эффекта.
    positive = [c for c in candidates if c["gain"] > 1e-12]
    if not positive:
        return None
    typical = median(c["gain"] for c in positive)
    sample = min(positive, key=lambda c: (abs(c["gain"] - typical), c["run"]))
    count, order = sample["removed_edges"], sample["order"]
    inside, outside = all_edges.copy(), expanded.copy()
    inside.remove_edges_from(order[:count])
    outside.remove_edges_from(segment for edge in order[:count] for segment in mapping[edge])
    component_ids = {n: i for i, component in enumerate(nx.connected_components(inside)) for n in component}
    internal = set(main)
    for component in sorted(nx.connected_components(outside), key=lambda c: (-len(c & internal), min(c))):
        groups = {}
        for node in sorted(component & internal):
            groups.setdefault(component_ids[node], []).append(node)
        if len(groups) < 2:
            continue
        parts = sorted(groups.values(), key=lambda nodes: (-len(nodes), min(nodes)))
        a, b = min(((a, b) for a in parts[0] for b in parts[1]),
                   key=lambda pair: ((main.nodes[pair[0]]["x"] - main.nodes[pair[1]]["x"]) ** 2
                                     + (main.nodes[pair[0]]["y"] - main.nodes[pair[1]]["y"]) ** 2, pair))
        nodes = nx.shortest_path(outside, a, b, weight="length")
        segments = [(u, v, min(outside[u][v], key=lambda k: (outside[u][v][k]["length"], k)))
                    for u, v in zip(nodes, nodes[1:])]
        outside_length = sum(outside.get_edge_data(*e)["geometry"].difference(polygon).length for e in segments)
        if outside_length <= 0:
            continue
        return dict(run=sample["run"], seed=sample["seed"], q_requested=sample["q_requested"], q=sample["q"],
                    removed_edges=count, endpoint_a=a, endpoint_b=b, path_nodes=nodes, path_segments=segments,
                    route_length_m=sum(outside.get_edge_data(*e)["length"] for e in segments),
                    route_outside_district_m=outside_length,
                    outside_vertices=sum(not polygon.covers(Point(outside.nodes[n]["x"], outside.nodes[n]["y"])) for n in nodes),
                    disconnected_in_all_edges=True, connected_with_buffer=True,
                    positive_cases=len(positive), total_cases=len(candidates),
                    selection="median expanded-minus-boundary-return S1 gain among positive random runs at q_requested=0.2",
                    closed_main_edges=order[:count])
    return None


def calculate(snapshot, output, config_path, archive=Path("reports/t13_snapshot/inputs_and_runs.zip")):
    archive = unpack_snapshot(snapshot, archive)
    config = tomllib.loads(config_path.read_text())["boundary_check"]
    if config["crs"] != "EPSG:32637" or config["reference_variant"] != "MAIN":
        raise ValueError("Для сравнения нужны метрическая CRS исходного MAIN и те же единицы закрытия")
    buffer_m = config["buffer_m"]
    if buffer_m != 500:
        raise ValueError("Этот отчёт и его подписи используют 500 м; для другого масштаба обновите подписи")
    tables = snapshot / "tables"
    manifest_path = tables / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    qs = manifest["q_requested"]
    width = len(qs)
    rng = np.random.default_rng(SEED)
    summaries, run_rows, thresholds, gains = [], [], [], []
    diagnostics, examples, map_inputs = {}, {}, {}
    for district in manifest["config"]["districts"]:
        slug = district["slug"]
        main, polygon, info = load_snapshot(snapshot / "data", district)
        for field in ("graph_sha256", "boundary_sha256", "metadata_sha256"):
            if info[field] != manifest["districts"][slug][field]:
                raise ValueError("MAIN не соответствует серии T13")
        meta = json.loads((snapshot / "data/processed" / f"{slug}_metadata.json").read_text())
        paths = {"directed": snapshot / "data/raw" / f"{slug}_directed.graphml",
                 "all_edges": snapshot / "data/processed" / f"{slug}_all_edges.graphml"}
        for name, path in paths.items():
            if sha256(path) != meta["graphs"][name]["sha256"]:
                raise ValueError(f"Изменился исходный граф {name}")
        directed, all_edges = (load_road_graphml(paths[name]) for name in ("directed", "all_edges"))
        if set(all_edges) != set(main):
            raise ValueError("MAIN и ALL_EDGES имеют разные внутренние вершины")
        project = Transformer.from_crs(4326, 32637, always_xy=True).transform
        acquisition = _project_geometry(box(*meta["download"]["acquisition_area"]["bounds"]), project)
        expanded, buffer, mapping, audit = build_buffer_network(main, directed, polygon, acquisition, buffer_m)
        audit["returned_boundary_edges"] = verify_boundary_return(main, all_edges, expanded, mapping)
        audit["source_sha256"] = dict(main=info["graph_sha256"], boundary=info["boundary_sha256"],
                                      **{name: sha256(path) for name, path in paths.items()})
        diagnostics[slug] = audit
        map_inputs[slug] = main, expanded, polygon, buffer
        (output / f"{slug}_mapping.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
        print(f"{slug}: буфер покрыт снимком, {len(main)} внутренних и {len(expanded) - len(main)} дополнительных вершин", flush=True)
        returned_mapping = {edge: [edge] for edge in edge_ids(main)}
        for scenario in SCENARIOS:
            path = tables / f"runs_{slug}_{scenario}.csv"
            reference = read_runs(path, slug, scenario, manifest)
            records = read_csv(path)
            by_model = {model: [] for model in MODELS}
            candidates = []
            for run_id, original in enumerate(reference, 1):
                selected = sorted((r for r in records if int(r["run"]) == run_id), key=lambda r: float(r["q_requested"]))
                order, _, restored = restore_experiment(main, polygon, selected, scenario)
                returned = expanded_curve(main, all_edges, order, qs, returned_mapping)
                outside = expanded_curve(main, expanded, order, qs, mapping)
                by_model["main"].append(restored)
                by_model["boundary_return"].append(returned)
                by_model["buffer"].append(outside)
                for i, (base, edge_return, external) in enumerate(zip(restored, returned, outside, strict=True)):
                    if (base["removed_edges"] != edge_return["removed_edges"] or base["removed_edges"] != external["removed_edges"]
                            or base["s1"] > edge_return["s1"] + 1e-12 or edge_return["s1"] > external["s1"] + 1e-12
                            or base["components"] < edge_return["components"] or edge_return["components"] < external["components"]):
                        raise ValueError("Нарушена сопоставимость закрытий или вложенность моделей")
                    run_rows.append(dict(
                        district=slug, scenario=scenario, run=run_id, seed=int(selected[0]["seed"]),
                        q_requested=qs[i], q=base["q"], removed_edges=base["removed_edges"], internal_nodes=len(main),
                        main_s1=base["s1"], main_s2=base["s2"], main_components=base["components"],
                        boundary_return_s1=edge_return["s1"], boundary_return_s2=edge_return["s2"], boundary_return_components=edge_return["components"],
                        buffer_s1=external["s1"], buffer_s2=external["s2"], buffer_components=external["components"],
                        total_s1_gain=external["s1"] - base["s1"], external_only_s1_gain=external["s1"] - edge_return["s1"]))
                    if scenario == "random" and qs[i] == 0.2:
                        candidates.append(dict(run=run_id, seed=int(selected[0]["seed"]), order=order,
                                               gain=external["s1"] - edge_return["s1"], **{k: base[k] for k in ("q_requested", "q", "removed_edges")}))
                if run_id % 50 == 0:
                    print(f"{slug}/{scenario}: {run_id}/100 парных опытов", flush=True)
            values = np.array([[r[metric] for model in MODELS for metric in ("s1", "s2") for r in by_model[model][run]]
                               for run in range(manifest["repetitions"])])
            boot = bootstrap_trajectories(values, SAMPLES, rng)
            mean = values.mean(axis=0)
            constant = np.all(values == values[0], axis=0)
            mean[constant] = values[0, constant]
            lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
            for model_index, model in enumerate(MODELS):
                offset = model_index * 2 * width
                for i, q in enumerate(qs):
                    states = [run[i] for run in by_model[model]]
                    summaries.append(dict(district=slug, scenario=scenario, model=model, q_requested=q,
                                          q=states[0]["q"], internal_nodes=len(main), repetitions=len(states),
                                          mean_s1=mean[offset + i], s1_lower_95=lower[offset + i], s1_upper_95=upper[offset + i],
                                          mean_s2=mean[offset + width + i], s2_lower_95=lower[offset + width + i], s2_upper_95=upper[offset + width + i],
                                          mean_internal_components=np.mean([r["components"] for r in states])))
                s2 = mean[offset + width:offset + 2 * width]
                peak = np.flatnonzero(np.isclose(s2, s2.max(), rtol=1e-9, atol=1e-12))
                boot_s2 = boot[:, offset + width:offset + 2 * width]
                peak_mask = np.isclose(boot_s2, boot_s2.max(axis=1, keepdims=True), rtol=1e-9, atol=1e-12)
                actual = np.array([r["q"] for r in by_model[model][0]])
                first, last = actual[peak_mask.argmax(axis=1)], actual[width - 1 - peak_mask[:, ::-1].argmax(axis=1)]
                thresholds.append(dict(district=slug, scenario=scenario, model=model,
                                       q_star_min=actual[peak[0]], q_star_max=actual[peak[-1]],
                                       q_star_lower_95=np.quantile(first, 0.025, method="lower"),
                                       q_star_upper_95=np.quantile(last, 0.975, method="higher"),
                                       boundary_peak=0 in peak or width - 1 in peak, tied_peak=len(peak) > 1))
            for name, left, right in (("buffer_minus_main", 2, 0), ("boundary_return_minus_main", 1, 0),
                                      ("buffer_minus_boundary_return", 2, 1)):
                difference = mean[left * 2 * width:left * 2 * width + width] - mean[right * 2 * width:right * 2 * width + width]
                paired_boot = boot[:, left * 2 * width:left * 2 * width + width] - boot[:, right * 2 * width:right * 2 * width + width]
                low, high = np.quantile(paired_boot, [0.025, 0.975], axis=0)
                for i, q in enumerate(qs):
                    gains.append(dict(district=slug, scenario=scenario, contrast=name, q_requested=q,
                                      mean_s1_gain=difference[i], lower_95=low[i], upper_95=high[i],
                                      positive_runs=sum(by_model[list(MODELS)[left]][run][i]["s1"] > by_model[list(MODELS)[right]][run][i]["s1"]
                                                        for run in range(manifest["repetitions"]))))
            if scenario == "random":
                examples[slug] = detour_example(main, all_edges, expanded, mapping, candidates, polygon)
    for name, rows in (("boundary_sensitivity", summaries), ("paired_runs", run_rows),
                       ("paired_gains", gains), ("thresholds", thresholds)):
        write_csv(output / f"{name}.csv", rows)
    (output / "detour_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n")
    plot_results(output, summaries, gains, examples, map_inputs)
    result = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), snapshot="T13_2026-12-14",
                  python=platform.python_version(),
                  versions={name: version(name) for name in ("networkx", "numpy", "shapely", "pyproj", "matplotlib")},
                  archive_sha256=sha256(archive), source_manifest_sha256=sha256(manifest_path),
                  config_sha256=sha256(config_path), buffer_m=buffer_m, bootstrap_seed=SEED, bootstrap_samples=SAMPLES,
                  bootstrap="paired resampling of whole trajectories, same weights across models and q",
                  denominator="original MAIN nodes only, including initial isolates",
                  closed_units="same MAIN edges; all mapped raw segments deleted together; all other edges remain open",
                  git_commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
                  code_sha256={str(p): sha256(p) for p in map(Path, ["scripts/run_boundary_check.py", "src/road_percolation/buffer_network.py",
                                                                   "src/road_percolation/boundary.py", "src/road_percolation/simulation.py"])},
                  files={p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()})
    (output / "analysis_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


def plot_results(output, summaries, gains, examples, inputs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    colors = {"main": "#2864a6", "boundary_return": "#db892a", "buffer": "#29916e"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True, sharey=True)
    for i, district in enumerate(NAMES):
        for j, scenario in enumerate(SCENARIOS):
            ax = axes[i, j]
            for model in MODELS:
                rows = [r for r in summaries if (r["district"], r["scenario"], r["model"]) == (district, scenario, model)]
                x = [r["q"] for r in rows]
                ax.plot(x, [r["mean_s1"] for r in rows], color=colors[model], label=MODELS[model],
                        ls="--" if model == "boundary_return" else "-")
                ax.fill_between(x, [r["s1_lower_95"] for r in rows], [r["s1_upper_95"] for r in rows], color=colors[model], alpha=0.1, linewidth=0)
            ax.set(title=f"{NAMES[district]} · {SCENARIOS[scenario]}", xlabel="Доля закрытых участков MAIN",
                   ylabel="Доля исходных внутренних точек · S1", xlim=(0, 1), ylim=(0, 1))
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Сохраняется ли связность, если разрешить внешние объезды?", fontsize=15)
    fig.supxlabel("Те же 100 порядков закрытий · внешние дороги открыты · поточечные 95% парные бутстрэп-интервалы", fontsize=9)
    fig.savefig(output / "boundary_curves.png", dpi=190)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True, sharey=True)
    for i, district in enumerate(NAMES):
        for j, scenario in enumerate(SCENARIOS):
            ax = axes[i, j]
            for contrast, label, color in (("buffer_minus_main", "Весь выигрыш против MAIN", "#2864a6"),
                                           ("buffer_minus_boundary_return", "После возврата граничных участков", "#29916e")):
                rows = [r for r in gains if (r["district"], r["scenario"], r["contrast"]) == (district, scenario, contrast)]
                x = [r["q_requested"] for r in rows]
                ax.plot(x, [r["mean_s1_gain"] for r in rows], color=color, label=label)
                ax.fill_between(x, [r["lower_95"] for r in rows], [r["upper_95"] for r in rows], color=color, alpha=0.16, linewidth=0)
            ax.set(title=f"{NAMES[district]} · {SCENARIOS[scenario]}", xlabel="Запрошенная доля закрытий MAIN",
                   ylabel="Прирост средней S1", xlim=(0, 1))
            ax.axhline(0, color="#666666", lw=0.7)
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Отдельно: возврат граничных дорог и дополнительные внешние маршруты", fontsize=14)
    fig.supxlabel("Буфер 500 м · одинаковые внутренние вершины и закрытия · интервалы парные и поточечные", fontsize=9)
    fig.savefig(output / "boundary_gains.png", dpi=190)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), layout="constrained")
    span = max(max(buffer.bounds[2] - buffer.bounds[0], buffer.bounds[3] - buffer.bounds[1]) for _, _, _, buffer in inputs.values()) * 1.08
    for ax, district in zip(axes, NAMES, strict=True):
        main, expanded, polygon, buffer = inputs[district]
        parts = buffer.geoms if buffer.geom_type == "MultiPolygon" else [buffer]
        for part in parts:
            ax.fill(*part.exterior.xy, facecolor="#f4f6f7", edgecolor="#89939c", linestyle="--", lw=0.8)
        parts = polygon.geoms if polygon.geom_type == "MultiPolygon" else [polygon]
        for part in parts:
            ax.plot(*part.exterior.xy, color="#2864a6", lw=1)
        ax.add_collection(LineCollection([list(d["geometry"].coords) for _, _, d in expanded.edges(data=True)], colors="#cbd2d8", linewidths=0.4))
        example = examples[district]
        if example:
            ax.add_collection(LineCollection([list(expanded.get_edge_data(*e)["geometry"].coords) for e in example["path_segments"]], colors="#168a60", linewidths=2.8, zorder=4))
            for name, node in (("A", example["endpoint_a"]), ("B", example["endpoint_b"])):
                x, y = expanded.nodes[node]["x"], expanded.nodes[node]["y"]
                color = "#2864a6" if name == "A" else "#db892a"
                ax.scatter(x, y, s=60 if name == "A" else 24, color=color,
                           marker="o" if name == "A" else "s", edgecolor="white", linewidth=0.6, zorder=5)
                ax.annotate(name, (x, y), xytext=(-20, 18) if name == "A" else (20, -22),
                            textcoords="offset points", fontsize=11, fontweight="bold", color=color,
                            arrowprops=dict(arrowstyle="-", color=color, linewidth=0.8), zorder=6)
            ax.text(0.02, 0.01, f"Опыт {example['run']} · закрыто {example['q']:.1%}\n"
                    f"Маршрут вне района: {example['route_outside_district_m']:.0f} м\nseed {example['seed']}", transform=ax.transAxes,
                    fontsize=9, bbox=dict(facecolor="white", alpha=0.9, edgecolor="none"))
        xmin, ymin, xmax, ymax = buffer.bounds
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        ax.set(xlim=(cx - span / 2, cx + span / 2), ylim=(cy - span / 2, cy + span / 2), aspect="equal")
        x, y = cx + span * 0.28, cy - span * 0.43
        ax.plot([x, x + 500], [y, y], color="#172a35", lw=2, marker="|", markersize=6)
        ax.text(x + 250, y + 55, "500 м", fontsize=8, ha="center")
        ax.set_axis_off()
        ax.set_title(NAMES[district], fontsize=14)
    fig.suptitle("Примеры маршрутов: точки A и B соединяются через соседние территории", fontsize=14)
    fig.legend(handles=[Line2D([], [], color="#2864a6", label="Граница района"),
                        Line2D([], [], color="#89939c", ls="--", label="Граница буфера 500 м"),
                        Line2D([], [], color="#168a60", lw=2.5, label="Доступный внешний маршрут")],
               loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, fontsize=9, frameon=False)
    fig.supxlabel("Случайные закрытия · A и B — близкие, но разные узлы графа, не соединённые в контрольной модели\n"
                  "Иллюстрации из опытов с положительным выигрышем · EPSG:32637 · © OpenStreetMap contributors · openstreetmap.org/copyright", fontsize=8)
    fig.savefig(output / "detour_examples.png", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("cache/t14-inputs"))
    parser.add_argument("--output", type=Path, default=Path("reports/t15_boundary"))
    parser.add_argument("--config", type=Path, default=Path("configs/boundary-check.toml"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Выберите новый выходной каталог: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staging = Path(temporary) / "boundary"
        staging.mkdir()
        calculate(args.snapshot, staging, args.config)
        staging.rename(args.output)


if __name__ == "__main__":
    main()
