"""Build baseline.csv and both ALL_EDGES maps from local road snapshots."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import tomllib
from xml.etree.ElementTree import ParseError

import networkx as nx

from road_percolation.baseline import analyze_connectivity, component_map, validate_map_data


ROOT = Path(__file__).resolve().parents[1]
DISTRICTS = ("khamovniki", "basmanny")
VARIANTS = ("ALL_EDGES", "MAIN")


def _check_metadata(path, slug, graph_paths):
    if not path.exists():
        return
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata["district"]["slug"] != slug:
            raise ValueError(f"ожидается район {slug}")
        for variant, graph_path in graph_paths.items():
            expected = metadata["graphs"][variant.lower()]["sha256"]
            with graph_path.open("rb") as file:
                actual = file_digest(file, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"не совпадает SHA-256 графа {graph_path.name}")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def _read_snapshot(path):
    from road_percolation.road_graphml import load_road_graphml

    try:
        graph = load_road_graphml(path)
        metrics, components = analyze_connectivity(graph)
        validate_map_data(graph)
    except (nx.NetworkXException, ParseError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    return graph, metrics, components


def _count_excluded_edges(all_edges, main):
    if all_edges.nodes != main.nodes:
        raise ValueError("варианты ALL_EDGES и MAIN должны содержать одни и те же вершины")
    for u, v, key in main.edges(keys=True):
        if not all_edges.has_edge(u, v, key):
            raise ValueError(f"ребра {(u, v, key)} из MAIN нет в ALL_EDGES")
    return all_edges.number_of_edges() - main.number_of_edges()


def _publish_reports(directory, outputs):
    backups = {}
    for path in outputs:
        if path.exists():
            backup = directory / f"{path.name}.previous"
            copy2(path, backup)
            backups[path] = backup

    published = []
    try:
        for path in outputs:
            (directory / path.name).replace(path)
            published.append(path)
    except OSError:
        for path in reversed(published):
            if path in backups:
                backups[path].replace(path)
            else:
                path.unlink(missing_ok=True)
        raise


def build_baseline(root, config_path):
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    names = {district["slug"]: district["name"] for district in config["districts"]}
    for slug in DISTRICTS:
        if not isinstance(names.get(slug), str) or not names[slug].strip():
            raise ValueError(f"{config_path}: задайте название района {slug}")

    processed = root / "data/processed"
    paths = {
        slug: {
            "ALL_EDGES": processed / f"{slug}_all_edges.graphml",
            "MAIN": processed / f"{slug}.graphml",
        }
        for slug in DISTRICTS
    }
    missing = [str(path.relative_to(root)) for variants in paths.values() for path in variants.values()
               if not path.is_file()]
    if missing:
        raise FileNotFoundError("Отсутствуют подготовленные графы из задачи №5:\n  " + "\n  ".join(missing))

    rows = []
    maps = {}
    for slug in DISTRICTS:
        _check_metadata(processed / f"{slug}_metadata.json", slug, paths[slug])
        all_edges, all_metrics, components = _read_snapshot(paths[slug]["ALL_EDGES"])
        main, main_metrics, _ = _read_snapshot(paths[slug]["MAIN"])
        try:
            excluded = _count_excluded_edges(all_edges, main)
        except ValueError as error:
            raise ValueError(f"{slug}: {error}") from error
        for variant, metrics in zip(VARIANTS, (all_metrics, main_metrics), strict=True):
            rows.append({
                "district": slug,
                "variant": variant,
                **metrics,
                "component_sizes": json.dumps(metrics["component_sizes"]),
                "graph_path": paths[slug][variant].relative_to(root).as_posix(),
                "excluded_boundary_edges": excluded if variant == "MAIN" else 0,
            })
        maps[slug] = all_edges, components, all_metrics

    reports = root / "reports"
    table = reports / "tables/baseline.csv"
    figures = {slug: reports / "figures" / f"{slug}_baseline.png" for slug in DISTRICTS}
    outputs = [*figures.values(), table]
    table.parent.mkdir(parents=True, exist_ok=True)
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=reports, prefix=".baseline-") as temporary:
        directory = Path(temporary)
        with (directory / table.name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for slug, path in figures.items():
            graph, components, metrics = maps[slug]
            figure = component_map(graph, components, metrics, names[slug])
            figure.savefig(directory / path.name, dpi=180, bbox_inches="tight")
        _publish_reports(directory, outputs)
    return [table, *figures.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.toml")
    args = parser.parse_args()
    try:
        outputs = build_baseline(ROOT, args.config)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    for path in outputs:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
