"""Карты одного проверенного опыта: до, около пика средней S2 и после."""

import argparse
import csv
from datetime import datetime, timezone
import json
from math import isclose
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import networkx as nx

from analyze_experiments import read_runs
from road_percolation.simulation import curve, local_order, random_order, sample_local_center
from run_experiments import load_snapshot, sha256, write_csv


COLORS = ["#2463a6", "#e28b27", "#8f63a6", "#319789", "#b96880", "#798d42"]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def choose_stages(summary):
    """При нескольких пиках берём первый; краевой максимум помечаем отдельно."""
    peak = max(float(row["mean_s2"]) for row in summary)
    candidates = [i for i, row in enumerate(summary)
                  if isclose(float(row["mean_s2"]), peak, rel_tol=1e-9, abs_tol=1e-12)]
    middle = candidates[0]
    boundary_peak = middle in (0, len(summary) - 1)
    if middle == 0:
        middle = next(i for i, row in enumerate(summary) if float(row["q_requested"]) > 0)
    return [0, middle, min(middle + 5, len(summary) - 1)], candidates, boundary_peak


def choose_run(records, q):
    at_stage = [row for row in records if float(row["q_requested"]) == q]
    typical = median(float(row["s1"]) for row in at_stage)
    distance = min(abs(float(row["s1"]) - typical) for row in at_stage)
    tied = [row for row in at_stage
            if isclose(abs(float(row["s1"]) - typical), distance, rel_tol=1e-12, abs_tol=1e-12)]
    selected = min(tied, key=lambda row: int(row["run"]))
    return sorted((row for row in records if row["run"] == selected["run"]),
                  key=lambda row: float(row["q_requested"]))


def restore_experiment(graph, polygon, records, scenario):
    first = records[0]
    seed = int(first["seed"])
    center = None
    if scenario == "local":
        center = (float(first["center_x_m"]), float(first["center_y_m"]))
        if center != sample_local_center(polygon, seed):
            raise ValueError("Центр не воспроизводится по сохранённому seed")
    order = local_order(graph, center, seed) if scenario == "local" else random_order(graph, seed)
    restored = curve(graph, order, [float(row["q_requested"]) for row in records])
    for expected, actual in zip(records, restored, strict=True):
        for key in ("removed_edges", "components"):
            if int(expected[key]) != actual[key]:
                raise ValueError(f"Опыт не воспроизводится: {key}, q={expected['q_requested']}")
        for key in ("q", "s1", "s2", "removed_length_m", "removed_length_fraction"):
            if not isclose(float(expected[key]), actual[key], rel_tol=1e-12, abs_tol=1e-9):
                raise ValueError(f"Опыт не воспроизводится: {key}, q={expected['q_requested']}")
    return order, center, restored


def draw_stage(ax, graph, polygon, order, row, center, title, span):
    remaining = graph.copy()
    count = row["removed_edges"]
    remaining.remove_edges_from(order[:count])
    components = sorted(nx.connected_components(remaining), key=lambda c: (-len(c), min(c)))
    rank = {node: i for i, component in enumerate(components) for node in component}
    def color(node):
        return COLORS[min(rank[node], len(COLORS) - 1)]
    polygons = polygon.geoms if polygon.geom_type == "MultiPolygon" else [polygon]
    for part in polygons:
        ax.fill(*part.exterior.xy, facecolor="#f6f7f8", edgecolor="#87909a", lw=0.8, zorder=0)
        for hole in part.interiors:
            ax.fill(*hole.xy, color="white", zorder=0)
    def coordinates(edge):
        data = graph.get_edge_data(*edge)
        if data.get("geometry") is not None:
            return list(data["geometry"].coords)
        u, v, _ = edge
        return [(graph.nodes[n]["x"], graph.nodes[n]["y"]) for n in (u, v)]
    ax.add_collection(LineCollection([coordinates(e) for e in order[:count]],
                                    colors="#c2c7cd", linewidths=0.65,
                                    linestyles="dashed", zorder=1))
    opened = order[count:]
    ax.add_collection(LineCollection([coordinates(e) for e in opened],
                                    colors=[color(e[0]) for e in opened], linewidths=1.25, zorder=2))
    isolates = list(nx.isolates(remaining))
    ax.scatter([remaining.nodes[n]["x"] for n in isolates],
               [remaining.nodes[n]["y"] for n in isolates],
               c=[color(n) for n in isolates], s=5, linewidths=0, zorder=3)
    if center is not None:
        ax.scatter(*center, marker="+", s=90, color="#172a35", linewidths=1.8, zorder=5)
    xmin, ymin, xmax, ymax = polygon.bounds
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    pad = span * 0.07
    half = span / 2 + pad
    ax.set(xlim=(cx - half, cx + half), ylim=(cy - half, cy + half), aspect="equal")
    ax.set_axis_off()
    ax.set_title(f"{title}\nЗакрыто {row['q']:.1%}\n{count} из {len(order)} участков",
                 fontsize=11, color="#172a35", pad=9)
    ax.text(0.02, 0.02, f"В крупнейшей части: {row['s1']:.1%} точек\n"
            f"Во второй: {row['s2']:.1%} · частей: {row['components']}",
            transform=ax.transAxes, fontsize=8.5, va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=4), zorder=6)
    ax.annotate("С", xy=(0.95, 0.95), xytext=(0.95, 0.85), xycoords="axes fraction",
                ha="center", fontsize=9, arrowprops=dict(arrowstyle="->", color="#172a35"))
    length = 500
    x, y = cx + half - length - pad, cy - half + pad * 0.45
    ax.plot([x, x + length], [y, y], color="#172a35", lw=2, marker="|", markersize=6)
    ax.text(x + length / 2, y + pad * 0.15, "500 м", ha="center", fontsize=8)


def plot_maps(data, reports, output, series_label):
    tables = reports / "tables"
    manifest_path = tables / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["mode"] != "main":
        raise ValueError("Для карт нужен манифест основной серии")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Каталог карт уже содержит файлы: {output}")
    output.mkdir(parents=True, exist_ok=True)
    index, sources = [], {}
    snapshots = [(district, load_snapshot(data, district)) for district in manifest["config"]["districts"]]
    span = max(max(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1])
               for _, (_, p, _) in snapshots)
    with PdfPages(output / "all_closure_maps.pdf") as book:
        for district, (graph, polygon, info) in snapshots:
            slug = district["slug"]
            for key in ("graph_sha256", "boundary_sha256", "metadata_sha256"):
                if info[key] != manifest["districts"][slug][key]:
                    raise ValueError(f"{slug}: входные данные не соответствуют серии")
            for scenario in manifest["config"]["experiment"]["scenarios"]:
                runs_path = tables / f"runs_{slug}_{scenario}.csv"
                curves = read_runs(runs_path, slug, scenario, manifest)
                summary_path = tables / f"summary_{slug}_{scenario}.csv"
                summary = read_csv(summary_path)
                if len(summary) != len(manifest["q_requested"]):
                    raise ValueError("Неполная сетка в сводке")
                for i, row in enumerate(summary):
                    if float(row["q_requested"]) != manifest["q_requested"][i]:
                        raise ValueError("Сводка использует другую сетку")
                    for metric in ("s1", "s2"):
                        mean = sum(c[i][metric] for c in curves) / len(curves)
                        if not isclose(mean, float(row[f"mean_{metric}"]), rel_tol=1e-12, abs_tol=1e-12):
                            raise ValueError("Средние не соответствуют полным траекториям")
                stages, candidates, boundary_peak = choose_stages(summary)
                records = choose_run(read_csv(runs_path), float(summary[stages[1]]["q_requested"]))
                order, center, restored = restore_experiment(graph, polygon, records, scenario)
                scenario_name = "случайные перекрытия" if scenario == "random" else "локальные перекрытия"
                heading = f"{district['name']} · {scenario_name}"
                titles = ["До перекрытий", "Около пика средней S2", "Дальнейшие перекрытия"]
                if boundary_peak:
                    titles[1] = "Первый шаг после начала" if candidates[0] == 0 else "Краевой максимум"
                peak_note = ("Максимум средней S2 — на краю сетки; внутренний порог не локализован."
                             if boundary_peak else "Средний кадр выбран по пику средней S2; показан отдельный опыт.")
                if len(candidates) > 1:
                    peak_note += " Пиков несколько; выбран первый."
                first = records[0]
                details = f"Опыт {first['run']} · seed {first['seed']} · {series_label}"
                footnote = (peak_note + "\n" + details + "\n"
                            "© OpenStreetMap contributors · https://www.openstreetmap.org/copyright · EPSG:32637")
                handles = [Line2D([], [], color=COLORS[0], lw=2, label="Крупнейшая часть"),
                           Line2D([], [], color=COLORS[1], lw=2, label="Вторая часть"),
                           Line2D([], [], color=COLORS[2], lw=2, label="Остальные — другими цветами"),
                           Line2D([], [], color="#a6adb5", lw=1, ls="--", label="Закрытые участки")]
                if center is not None:
                    handles.append(Line2D([], [], color="#172a35", marker="+", ls="", label="Центр перекрытий"))
                fig, axes = plt.subplots(1, 3, figsize=(15, 7.3))
                fig.subplots_adjust(left=0.025, right=0.975, top=0.79, bottom=0.19, wspace=0.12)
                for ax, position, title, stage in zip(axes, stages, titles, ("before", "near_threshold", "after")):
                    row = restored[position]
                    draw_stage(ax, graph, polygon, order, row, center, title, span)
                    stem = f"{slug}_{scenario}_{stage}"
                    single, single_ax = plt.subplots(figsize=(7, 8))
                    single.subplots_adjust(left=0.04, right=0.96, top=0.80, bottom=0.20)
                    draw_stage(single_ax, graph, polygon, order, row, center, title, span)
                    single.suptitle(heading, fontsize=14, fontweight="bold", y=0.97)
                    single.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2, fontsize=7.5, frameon=False)
                    single.text(0.04, 0.04, footnote, fontsize=7, linespacing=1.7)
                    single.savefig(output / f"{stem}.png", dpi=200, facecolor="white")
                    plt.close(single)
                    index.append(dict(district=slug, scenario=scenario, stage=stage,
                                      run=int(first["run"]), seed=int(first["seed"]),
                                      center_x_m=center[0] if center else "", center_y_m=center[1] if center else "",
                                      **row, file=f"{stem}.png", boundary_peak=boundary_peak))
                fig.suptitle(heading, fontsize=19, fontweight="bold", y=0.97, color="#172a35")
                fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.92),
                           ncol=len(handles), fontsize=9, frameon=False)
                fig.text(0.03, 0.035, footnote, fontsize=9, linespacing=1.7, color="#475861")
                stem = f"{slug}_{scenario}_stages"
                fig.savefig(output / f"{stem}.png", dpi=200, facecolor="white")
                fig.savefig(output / f"{stem}.pdf", facecolor="white")
                book.savefig(fig)
                plt.close(fig)
                sources[f"{slug}_{scenario}"] = {
                    "runs_sha256": sha256(runs_path), "summary_sha256": sha256(summary_path),
                    "graph_sha256": info["graph_sha256"], "boundary_sha256": info["boundary_sha256"],
                    "peak_candidates_requested": [float(summary[i]["q_requested"]) for i in candidates],
                    "boundary_peak": boundary_peak,
                }
                print(f"Карты: {heading}, опыт {first['run']}", flush=True)
    write_csv(output / "map_index.csv", index)
    result = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), series_label=series_label,
                  run_manifest_sha256=sha256(manifest_path), script_sha256=sha256(Path(__file__)),
                  representative="closest to median S1 at middle stage; ties: lowest run number",
                  colors="component rank within each frame, not persistent component identity",
                  map_extent_m=span * 1.14,
                  sources=sources,
                  files={p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()})
    (output / "map_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/figures/closure_maps"))
    parser.add_argument("--series-label", required=True, help="Явное обозначение серии и даты снимка")
    args = parser.parse_args()
    plot_maps(args.data_dir, args.reports_dir, args.output_dir, args.series_label)


if __name__ == "__main__":
    main()
