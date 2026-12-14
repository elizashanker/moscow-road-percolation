"""Парная проверка доступности по сохраненным пешеходным данным и метро."""

import argparse
from importlib.metadata import version
import platform
import json
from pathlib import Path
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx
import osmnx as ox
from shapely.geometry import LineString, Point, shape

from complete_comparison import read_csv
from plot_closure_maps import restore_experiment
from road_percolation.multimodal import compare_access, transit_graph
from road_percolation.road_graphml import load_road_graphml
from run_experiments import load_snapshot, sha256, write_csv


NAMES = {"khamovniki": "Хамовники", "basmanny": "Басманный район"}
SCENARIOS = {"random": "Случайные", "local": "Локальные"}


def pedestrian_graph(raw, polygon):
    walk = nx.MultiGraph(crs="EPSG:4326")
    for node, attrs in raw.nodes(data=True):
        if polygon.covers(Point(attrs["x"], attrs["y"])):
            walk.add_node(node, **attrs)
    for u, v, attrs in raw.edges(data=True):
        if u not in walk or v not in walk or u == v or attrs.get("access") in {"no", "private", "customers"}:
            continue
        line = LineString([(walk.nodes[n]["x"], walk.nodes[n]["y"]) for n in (u, v)])
        if polygon.covers(line):
            walk.add_edge(u, v, key=int(attrs["osmid"]))
    return walk


def map_closures(main, directed, walk):
    mapped = {}
    for u, v, key, attrs in main.edges(keys=True, data=True):
        matches = set()
        for a, b, raw_key in attrs["source_edges"]:
            osmids = directed[a][b][raw_key]["osmid"]
            if not isinstance(osmids, (tuple, list)):
                osmids = [osmids]
            for osmid in osmids:
                identity = (min(a, b), max(a, b), int(osmid))
                if walk.has_edge(*identity):
                    matches.add(identity)
        mapped[u, v, key] = matches
    return mapped


def plot_outputs(rows, maps, output):
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(9, 6), layout="constrained")
    for i, (slug, name) in enumerate(NAMES.items()):
        for j, (scenario, title) in enumerate(SCENARIOS.items()):
            ax = axes[i, j]
            part = [r for r in rows if (r["district"], r["scenario"]) == (slug, scenario)]
            for field, label in [("walk_access", "Только пешком"), ("metro_access", "Пешком и метро")]:
                ax.plot([r["q"] for r in part], [r[field] for r in part],
                        ".-" if field == "walk_access" else "o--",
                        markerfacecolor="none" if field == "metro_access" else None, label=label)
            ax.set(title=f"{name}: {title.lower()}", xlabel="Доля закрытых участков MAIN",
                   ylabel="Доля доступных пар", ylim=(-0.02, 1.02))
            ax.grid(alpha=0.25)
            ax.legend()
    fig.savefig(output / "accessibility.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for ax, (slug, (walk, approaches)) in zip(axes, maps.items(), strict=True):
        coordinates = {n: (a["x"], a["y"]) for n, a in walk.nodes(data=True)}
        ax.add_collection(LineCollection([(coordinates[u], coordinates[v]) for u, v in walk.edges()],
                                        linewidths=0.35, colors="#637f92", label="Пешеходные связи"))
        locations = [coordinates[entrance] for entrance in sorted({p[0] for p in approaches})]
        if locations:
            ax.scatter(*zip(*locations), c="#af3020", s=18, label="Подтвержденные входы", zorder=5)
        ax.autoscale()
        ax.set(title=NAMES[slug], aspect=1.77, xlabel="Долгота", ylabel="Широта")
        ax.legend(loc="best")
    fig.text(0.5, 0.01, "© OpenStreetMap contributors · ODbL", ha="center")
    fig.savefig(output / "approaches.png", dpi=150)
    plt.close(fig)


def run(snapshot, pedestrian, config):
    run_manifest = json.loads((snapshot / "tables/run_manifest.json").read_text())
    rows, audit, maps = [], {}, {}
    for slug in config["districts"]:
        district = next(d for d in run_manifest["config"]["districts"] if d["slug"] == slug)
        main, projected, info = load_snapshot(snapshot / "data", district)
        if any(info[key] != run_manifest["districts"][slug][key]
               for key in ("boundary_sha256", "graph_sha256", "metadata_sha256")):
            raise ValueError(f"{slug}: снимок не соответствует основной серии")
        raw_path = snapshot / f"data/raw/{slug}_directed.graphml"
        metadata = json.loads((snapshot / f"data/processed/{slug}_metadata.json").read_text())
        if sha256(raw_path) != metadata["graphs"]["directed"]["sha256"]:
            raise ValueError(f"{slug}: изменились исходные направленные дуги")
        directed = load_road_graphml(raw_path)
        polygon = shape(json.loads((snapshot / f"data/raw/{slug}.geojson").read_text())["features"][0]["geometry"])
        xml, transit_path = pedestrian / f"{slug}_walk.osm", pedestrian / f"{slug}_metro.json"
        walk = pedestrian_graph(ox.graph_from_xml(xml, simplify=False, retain_all=True, bidirectional=True), polygon)
        transit = json.loads(transit_path.read_text())
        rail, entrances, route_ids, groups = transit_graph(transit, config["transfer_groups"])
        approaches = sorted((entrance, station) for entrance, served in entrances.items()
                            if entrance in walk and walk.degree(entrance) and len(served) == 1
                            for station in served if station in rail)
        boarding_stations = {station for _, station in approaches}
        points = set(main) & set(walk)
        mapped = map_closures(main, directed, walk)
        if not approaches:
            raise ValueError(f"{slug}: нет подтвержденных входов с пешим подходом")
        maps[slug] = walk, approaches
        audit[slug] = dict(walk_nodes=len(walk), walk_edges=walk.number_of_edges(),
                           points=sorted(points), mapped_main_edges=sum(map(bool, mapped.values())),
                           main_edges=main.number_of_edges(),
                           rail_edges=rail.number_of_edges(), rail_stations=len(rail),
                           approaches=approaches, investigated_route_ids=route_ids, transfer_group_ids=groups,
                           effective_rail_links=sorted(
                               (min(a, b), max(a, b), attrs["kind"]) for a, b, attrs in rail.edges(data=True)),
                           boarding_stations_sharing_a_rail_component=sorted(
                               sorted(boarding_stations & component)
                               for component in nx.connected_components(rail)
                               if boarding_stations & component),
                           walk_xml_sha256=sha256(xml), metro_json_sha256=sha256(transit_path),
                           baseline_sha256=info["graph_sha256"], trajectories={})
        for scenario in config["scenarios"]:
            path = snapshot / f"tables/runs_{slug}_{scenario}.csv"
            digest = sha256(path)
            if digest != run_manifest["tables"][path.name]["sha256"]:
                raise ValueError(f"{path}: не совпал SHA-256")
            audit[slug]["trajectories"][scenario] = digest
            original = read_csv(path)
            for run_id in config["runs"]:
                records = [r for r in original if int(r["run"]) == run_id]
                order, _, trajectory = restore_experiment(main, projected, records, scenario)
                for record, point in zip(records, trajectory, strict=True):
                    if point["q_requested"] not in config["q_requested"]:
                        continue
                    closed = set().union(*(mapped[edge] for edge in order[:point["removed_edges"]]))
                    metrics = compare_access(walk, rail, approaches, points, closed)
                    rows.append(dict(district=slug, scenario=scenario, run=run_id, seed=record["seed"],
                                     center_x_m=record["center_x_m"], center_y_m=record["center_y_m"],
                                     q_requested=point["q_requested"], q=point["q"],
                                     removed_main_edges=point["removed_edges"],
                                     removed_walk_edges=len(closed), **metrics))
    return rows, audit, maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--pedestrian", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/metro.toml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())["metro"]
    rows, audit, maps = run(args.snapshot, args.pedestrian, config)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "metro_comparison.csv", rows)
    manifest = dict(config=config, config_sha256=sha256(args.config),
                    code_sha256=sha256(Path(__file__)), districts=audit,
                    python=platform.python_version(),
                    versions={name: version(name) for name in
                              ("osmnx", "networkx", "shapely", "matplotlib", "numpy")},
                    baseline_manifest_sha256=sha256(args.snapshot / "tables/run_manifest.json"))
    (args.output / "metro_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    plot_outputs(rows, maps, args.output)


if __name__ == "__main__":
    main()
