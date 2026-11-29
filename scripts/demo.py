"""Offline demonstration, explicitly not Moscow data."""

import argparse
import csv
from pathlib import Path
from random import Random

import networkx as nx
from road_percolation.simulation import (
    curve, local_order, mean_curve, random_order, sample_local_center,
    threshold_candidates,
)


def plot_local_example(polygon, center, order, seed, result, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    closed_count = result["removed_edges"]
    for edges, color, width, label in [
        (order[closed_count:], "#b2b9c2", 1.4, "Открытые участки"),
        (order[:closed_count], "#b53626", 3.0, "Закрытые участки"),
    ]:
        axes.add_collection(LineCollection(edges, colors=color, linewidths=width, label=label))
    axes.plot(*polygon.exterior.xy, linestyle="--", color="#4b5563", label="Граница полигона")
    axes.scatter(*center, marker="*", s=190, color="#183966", zorder=5, label="Центр")
    axes.set(
        title="Локальные перекрытия на синтетической решётке\n"
              f"Закрыто {closed_count} из {len(order)} участков "
              f"({result['q']:.1%}), seed={seed}",
        xlabel="x, м", ylabel="y, м", aspect="equal",
    )
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-figure", action="store_true",
                        help="Save the synthetic local closure example (requires .[geo])")
    args = parser.parse_args()
    coordinates = range(0, 800, 100)
    graph = nx.grid_2d_graph(coordinates, coordinates)
    for (x, y) in graph:
        graph.nodes[(x, y)].update(x=x, y=y)
    nx.set_edge_attributes(graph, 100.0, "length")
    extent = coordinates[-1]
    polygon = None
    if args.local_figure:
        from shapely.geometry import box

        polygon = box(0, 0, extent, extent)
    qs = [i / 50 for i in range(51)]
    reports = Path(__file__).resolve().parents[1] / "reports"
    output = reports / "tables"
    output.mkdir(parents=True, exist_ok=True)
    for scenario in ["random", "local"]:
        runs = []
        rows = []
        for seed in range(20):
            metadata = dict(seed=seed, scenario=scenario, data_source="synthetic_grid")
            if scenario == "random":
                order = random_order(graph, seed)
            else:
                if polygon is None:
                    rng = Random(seed)
                    center = (rng.uniform(0, extent), rng.uniform(0, extent))
                else:
                    center = sample_local_center(polygon, seed)
                order = local_order(graph, center, seed)
                metadata.update(center_x=center[0], center_y=center[1])
            run = curve(graph, order, qs)
            if scenario == "local" and polygon is not None and seed == 5:
                path = reports / "figures" / "local_closure_example.png"
                plot_local_example(polygon, center, order, seed, run[qs.index(0.2)], path)
            runs.append(run)
            rows.extend(dict(row, **metadata) for row in run)
        summary = mean_curve(runs)
        for name, records in [(f"demo_{scenario}_runs.csv", rows), (f"demo_{scenario}_summary.csv", summary)]:
            with (output / name).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        print(f"Synthetic grid / {scenario}: q_star candidates = {threshold_candidates(summary)}")


if __name__ == "__main__":
    main()
