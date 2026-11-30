"""Run pilot or main road closures on saved OSM snapshots."""

import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
import hashlib
from importlib.metadata import version
import json
from math import floor
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import tomllib

from road_percolation.simulation import curve, local_order, random_order, sample_local_center


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def peak_rss_bytes():
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def fraction_grid(step):
    step = Decimal(str(step))
    if not step.is_finite() or not 0 < step <= 1:
        raise ValueError("q_step must be in (0, 1]")
    return [float(i * step) for i in range(int(1 // step) + 1) if i * step < 1] + [1.0]


def load_snapshot(data, district):
    import geopandas as gpd
    from road_percolation.baseline import analyze_connectivity, validate_map_data
    from road_percolation.road_graphml import load_road_graphml

    slug = district["slug"]
    graph_path = data / "processed" / f"{slug}.graphml"
    boundary_path = data / "raw" / f"{slug}.geojson"
    metadata_path = data / "processed" / f"{slug}_metadata.json"
    missing = [str(path) for path in (graph_path, boundary_path, metadata_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{slug}: missing T04/T05 snapshots: {', '.join(missing)}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    graph_hash = sha256(graph_path)
    boundary_hash = sha256(boundary_path)
    if (
        metadata["district"]["slug"] != slug
        or graph_hash != metadata["graphs"]["main"]["sha256"]
        or boundary_hash != metadata["boundary"]["sha256"]
    ):
        raise ValueError(f"{slug}: snapshot metadata does not match the MAIN graph or boundary")

    graph = load_road_graphml(graph_path)
    metrics, _ = analyze_connectivity(graph)
    validate_map_data(graph)
    total_length = metrics["total_length_m"]
    if total_length <= 0:
        raise ValueError(f"{slug}: invalid road lengths")

    crs = graph.graph["crs"]
    boundary = gpd.read_file(boundary_path).to_crs(crs)
    polygon = boundary.geometry.union_all()
    if polygon.geom_type not in {"Polygon", "MultiPolygon"} or not polygon.is_valid or polygon.area <= 0:
        raise ValueError(f"{slug}: expected a valid district polygon")
    return graph, polygon, {
        "graph": graph_path.name,
        "graph_variant": "MAIN",
        "graph_sha256": graph_hash,
        "boundary": boundary_path.name,
        "boundary_sha256": boundary_hash,
        "metadata_sha256": sha256(metadata_path),
        "boundary_source": metadata["boundary"],
        "download": {key: metadata["download"][key] for key in ("retrieved_at_utc", "endpoint", "requests")},
        "preparation_versions": metadata["versions"],
        "nodes": len(graph),
        "edges": graph.number_of_edges(),
        "total_length_m": total_length,
        "component_sizes": metrics["component_sizes"],
        "crs": crs,
    }


def verify_curve(rows, graph):
    m0 = graph.number_of_edges()
    if any(row["removed_edges"] != floor(Fraction(str(row["q_requested"])) * m0) for row in rows):
        raise ValueError("Closure counts do not match the requested q grid")
    if any(
        after["s1"] > before["s1"] or after["removed_length_m"] < before["removed_length_m"]
        for before, after in zip(rows, rows[1:])
    ):
        raise ValueError("Closure trajectory is not nested")
    if rows[0]["removed_edges"] or rows[-1]["removed_edges"] != m0 or rows[-1]["components"] != len(graph):
        raise ValueError("Closure trajectory has invalid endpoints")


def plot_pilot(path, graph, polygon, order, rows, center, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    lines = [list(graph.get_edge_data(*edge)["geometry"].coords) for edge in order]
    geometries = polygon.geoms if polygon.geom_type == "MultiPolygon" else [polygon]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, row in zip(axes, (rows[2], rows[5], rows[8])):
        for boundary in geometries:
            ax.plot(*boundary.exterior.xy, color="black", lw=0.7)
        count = row["removed_edges"]
        ax.add_collection(LineCollection(lines[count:], colors="#667788", linewidths=0.5))
        ax.add_collection(LineCollection(lines[:count], colors="#bf421b", linewidths=0.7))
        ax.scatter(*center, color="black", marker="+", zorder=3)
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(f'q = {row["q"]:.1%}, S1 = {row["s1"]:.2f}')
    fig.suptitle(f"{name} · локальные перекрытия · пилот, опыт 1")
    axes[-1].legend(handles=[
        Line2D([], [], color="#667788", label="Открыты"),
        Line2D([], [], color="#bf421b", label="Закрыты"),
        Line2D([], [], color="black", marker="+", linestyle="none", label="Центр"),
    ], loc="best")
    fig.supxlabel("© OpenStreetMap contributors · https://www.openstreetmap.org/copyright", fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(config_path, data, reports, pilot):
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    experiment = config["experiment"]
    prefix = "pilot" if pilot else "runs"
    repetitions = 5 if pilot else experiment["repetitions"]
    qs = fraction_grid(0.1 if pilot else experiment["q_step"])
    scenarios = experiment["scenarios"]
    districts = config["districts"]
    if type(repetitions) is not int or repetitions < 2 or sorted(scenarios) != ["local", "random"]:
        raise ValueError("Expected at least two repetitions and both closure scenarios")
    if not districts or len({district["slug"] for district in districts}) != len(districts):
        raise ValueError("Expected distinct district slugs")
    if experiment["directed"] or not experiment["retain_all_nodes"]:
        raise ValueError("Only undirected simulations retaining all nodes are supported")

    manifest = {
        "mode": "pilot" if pilot else "main",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "config_sha256": sha256(config_path),
        "source_sha256": {
            "runner": sha256(Path(__file__)),
            "simulation": sha256(Path(__file__).resolve().parents[1] / "src/road_percolation/simulation.py"),
        },
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, check=False,
        ).stdout.strip(),
        "versions": {
            name: version(name)
            for name in ("networkx", "osmnx", "geopandas", "shapely", "pyproj", "numpy", "matplotlib")
        },
        "python": sys.version,
        "repetitions": repetitions,
        "q_requested": qs,
        "districts": {},
        "tables": {},
    }
    master = Random(experiment["master_seed"])
    tables = reports / "tables"
    figures = reports / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    if pilot:
        figures.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=reports) as work:
        staging = Path(work)
        for district in districts:
            slug = district["slug"]
            graph, polygon, manifest["districts"][slug] = load_snapshot(data, district)
            for scenario in scenarios:
                records, timings = [], []
                for run_id in range(1, repetitions + 1):
                    start = perf_counter()
                    seed = master.getrandbits(64)
                    center = sample_local_center(polygon, seed) if scenario == "local" else (None, None)
                    order = local_order(graph, center, seed) if scenario == "local" else random_order(graph, seed)
                    rows = curve(graph, order, qs)
                    verify_curve(rows, graph)
                    timings.append(perf_counter() - start)
                    records.extend(
                        dict(district=slug, scenario=scenario, run=run_id, seed=seed,
                             center_x_m=center[0], center_y_m=center[1], **row)
                        for row in rows
                    )
                    if pilot and scenario == "local" and run_id == 1:
                        plot_pilot(staging / f"pilot_{slug}_local.png", graph, polygon, order, rows, center, district["name"])
                filename = f"{prefix}_{slug}_{scenario}.csv"
                write_csv(staging / filename, records)
                manifest["tables"][filename] = {
                    "sha256": sha256(staging / filename),
                    "rows": len(records),
                    "seconds_per_repetition": timings,
                }
                print(f"{slug}/{scenario}: {len(records)} rows in {sum(timings):.2f} s")
        manifest["peak_rss_bytes"] = peak_rss_bytes()
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest_file = staging / ("pilot_manifest.json" if pilot else "run_manifest.json")
        manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for path in sorted(staging.glob("*.csv")):
            path.replace(tables / path.name)
        for path in sorted(staging.glob("*.png")):
            path.replace(figures / path.name)
        manifest_file.replace(tables / manifest_file.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    try:
        run(args.config, args.data_dir, args.reports_dir, args.pilot)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
