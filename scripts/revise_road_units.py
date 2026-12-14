"""T19: перестроить четыре графа из сохраненных снимков без новой загрузки OSM.

Исправленные снимки и все зависимые расчеты сохраняются в отдельном каталоге.
Старые архивы остаются неизменными для проверки истории результатов.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from zipfile import ZipFile, ZIP_DEFLATED

import networkx as nx
import osmnx as ox
from shapely.geometry import shape

from analyze_experiments import analyze
from complete_comparison import calculate as compare_core, unpack_snapshot
from fetch_osm import stage_graph
from plot_closure_maps import plot_maps
from road_percolation.road_graphml import load_road_graphml
from road_percolation.road_graphs import graph_statistics, prepare_graphs, simplify_and_clip
from run_experiments import run, sha256, write_csv


def sources(graph):
    return Counter(tuple(s) for _, _, a in graph.edges(data=True) for s in a["source_edges"])


def rebuild(old, target, config_path):
    config = tomllib.loads(config_path.read_text())
    (target / "data/raw").mkdir(parents=True)
    (target / "data/processed").mkdir(parents=True)
    shutil.copyfile(config_path, target / "experiment.toml")
    audit = []
    for district in config["districts"]:
        slug = district["slug"]
        meta_path = old / f"data/processed/{slug}_metadata.json"
        meta = json.loads(meta_path.read_text())
        boundary = old / f"data/raw/{slug}.geojson"
        raw_path = old / f"data/raw/{slug}_directed.graphml"
        main_path = old / f"data/processed/{slug}.graphml"
        all_path = old / f"data/processed/{slug}_all_edges.graphml"
        for p, digest in [(boundary, meta["boundary"]["sha256"]),
                          (raw_path, meta["graphs"]["directed"]["sha256"]),
                          (main_path, meta["graphs"]["main"]["sha256"]),
                          (all_path, meta["graphs"]["all_edges"]["sha256"])]:
            if sha256(p) != digest:
                raise ValueError(f"Изменился исходный файл: {p}")
        directed = load_road_graphml(raw_path)
        polygon = shape(json.loads(boundary.read_text())["features"][0]["geometry"])
        clipped, clipping = simplify_and_clip(directed, polygon, meta["boundary"]["crs"], ox.simplification.simplify_graph)
        all_edges, main, diagnostics = prepare_graphs(
            clipped, polygon, meta["boundary"]["crs"], source_directed=directed,
            excluded_sources=(s for e in clipping["removed_edges"] for s in e["source_edges"]))
        diagnostics.update(after_simplification=clipping["before"], node_clipping=clipping)
        old_main, old_all = load_road_graphml(main_path), load_road_graphml(all_path)
        for before, after in [(old_main, main), (old_all, all_edges)]:
            if (set(before) != set(after) or sources(before) != sources(after)
                    or set(map(frozenset, nx.connected_components(before)))
                    != set(map(frozenset, nx.connected_components(after)))):
                raise ValueError(f"{slug}: изменились вершины, исходные сегменты или начальная связность")
        # Каждый новый участок должен быть объединением целых прежних единиц.
        owners = {tuple(s): (u, v, k) for u, v, k, a in old_main.edges(keys=True, data=True)
                  for s in a["source_edges"]}
        joined = []
        for u, v, k, attrs in main.edges(keys=True, data=True):
            group = sorted({owners[tuple(s)] for s in attrs["source_edges"]})
            if len(group) > 1:
                if len(group) != 2:
                    raise ValueError("Объединено больше двух прежних единиц")
                previous = [old_main.get_edge_data(*e) for e in group]
                if any(not attrs["geometry"].equals_exact(a["geometry"], 1e-7)
                       and not attrs["geometry"].equals_exact(a["geometry"].reverse(), 1e-7)
                       for a in previous):
                    raise ValueError("Объединены разные геометрии")
                joined.append(dict(new_edge=(u, v, k), old_edges=group, source_edges=attrs["source_edges"]))
        if len(joined) != old_main.number_of_edges() - main.number_of_edges():
            raise ValueError("Изменение числа ребер не объяснено встречными парами")
        row = dict(district=slug, nodes=len(main), old_edges=old_main.number_of_edges(),
                   new_edges=main.number_of_edges(), merged_opposite_pairs=len(joined),
                   old_length_m=sum(a["length"] for _, _, a in old_main.edges(data=True)),
                   new_length_m=sum(a["length"] for _, _, a in main.edges(data=True)),
                   source_main_sha256=sha256(main_path),
                   source_raw_sha256=sha256(raw_path), unchanged_nodes_sources_components=True)
        audit.append(row)
        (target / f"{slug}_merged_pairs.json").write_text(json.dumps(joined, indent=2) + "\n")
        for p in [boundary, raw_path]:
            shutil.copyfile(p, target / "data/raw" / p.name)
        graphs = {"directed": directed, "all_edges": all_edges, "main": main}
        for name, graph in graphs.items():
            if name == "directed":
                continue
            stage_graph(graph, target / "data/processed" / (f"{slug}.graphml" if name == "main" else f"{slug}_all_edges.graphml"))
        for name, graph in graphs.items():
            p = target / (f"data/raw/{slug}_directed.graphml" if name == "directed" else
                          f"data/processed/{slug}.graphml" if name == "main" else
                          f"data/processed/{slug}_all_edges.graphml")
            meta["graphs"][name] = dict(graph_statistics(graph), path=str(p.relative_to(target)), sha256=sha256(p))
        meta["preparation"] = diagnostics
        meta["correction"] = dict(task="T19", rule="missing primitive geometry reconstructed before reverse pairing",
                                  code_sha256=sha256(Path("src/road_percolation/road_graphs.py")),
                                  source_metadata_sha256=sha256(meta_path), **row)
        (target / f"data/processed/{slug}_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        print(f"{slug}: {row['old_edges']} → {row['new_edges']} участков; объединено {len(joined)} пар", flush=True)
    write_csv(target / "unit_audit.csv", audit)
    return audit


def archive_snapshot(snapshot, archive):
    paths = sorted(p for p in snapshot.rglob("*") if p.is_file())
    hashes = {str(p.relative_to(snapshot)): sha256(p) for p in paths}
    (snapshot / "archive_manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for p in paths + [snapshot / "archive_manifest.json"]:
            z.write(p, str(p.relative_to(snapshot)))
    archive.with_name("archive.sha256").write_text(f"{sha256(archive)}  {archive.name}\n")
    archive.with_name("archive_manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/t19_corrected"))
    parser.add_argument("--work", type=Path, default=Path("cache/t19"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    args.work.mkdir(parents=True, exist_ok=False)
    audits = []
    for label, source_archive, config in [
        ("core", Path("reports/t13_snapshot/inputs_and_runs.zip"), Path("configs/experiment.toml")),
        ("additional", Path("reports/t20_additional/inputs_and_runs.zip"), Path("configs/additional-districts.toml"))]:
        old, snapshot = args.work / f"old-{label}", args.work / label
        unpack_snapshot(old, source_archive)
        audits.extend(rebuild(old, snapshot, config))
        run(snapshot / "experiment.toml", snapshot / "data", snapshot, False)
        analyze(snapshot, 2000, 20261126)
        out = args.output / label
        archive_snapshot(snapshot, out / "inputs_and_runs.zip")
        shutil.copytree(snapshot / "tables", out / "tables")
        shutil.copytree(snapshot / "figures", out / "figures")
        plot_maps(snapshot / "data", snapshot, out / "maps", "T19 · исправленные единицы · OSM 14.12.2026")
    write_csv(args.output / "unit_audit.csv", audits)
    comparison = args.output / "comparison"
    comparison.mkdir()
    compare_core(args.work / "core", comparison, args.output / "core/inputs_and_runs.zip")
    subprocess.run([sys.executable, "scripts/compare_additional_districts.py", "--extension", str(args.work / "additional"),
                    "--core-archive", str(args.output / "core/inputs_and_runs.zip"),
                    "--core-comparison", str(comparison), "--output", str(args.output / "four_districts")], check=True)
    from run_boundary_check import calculate as boundary_check
    boundary = args.output / "boundary"
    boundary.mkdir()
    boundary_check(args.work / "core", boundary, Path("configs/boundary-check.toml"),
                   args.output / "core/inputs_and_runs.zip")
    from run_metro import run as metro_run, plot_outputs
    pedestrian = args.work / "pedestrian"
    with ZipFile("reports/metro/pedestrian_inputs.zip") as z:
        expected = json.loads(Path("reports/metro/archive_manifest.json").read_text())
        from hashlib import sha256 as digest
        for name, value in expected.items():
            if digest(z.read(name)).hexdigest() != value:
                raise ValueError("Изменился пеший архив")
        z.extractall(pedestrian)
    config = tomllib.loads(Path("configs/metro.toml").read_text())["metro"]
    rows, audit, maps = metro_run(args.work / "core", pedestrian, config)
    metro = args.output / "metro"
    metro.mkdir()
    write_csv(metro / "metro_comparison.csv", rows)
    (metro / "metro_manifest.json").write_text(json.dumps(dict(config=config, districts=audit), ensure_ascii=False, indent=2) + "\n")
    plot_outputs(rows, maps, metro)
    print("Готов исправленный комплект T19", flush=True)


if __name__ == "__main__":
    main()
