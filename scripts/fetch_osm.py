"""Сохраняет дорожные графы OSM для проверенных местных границ."""

import argparse
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
import tomllib

import geopandas as gpd
import osmnx as ox
from osmnx import _overpass
from pyproj import CRS
from pyproj.exceptions import CRSError
from shapely import box

from road_percolation.road_graphml import load_road_graphml, same_attributes, save_road_graphml
from road_percolation.road_graphs import METRIC_CRS, graph_statistics, prepare_graphs, simplify_and_clip


ROOT = Path(__file__).resolve().parents[1]
SOURCE_CRS = "EPSG:4326"
ACQUISITION_MARGIN_M = 500
BOUNDARIES = {
    "khamovniki": (
        1255987, "район Хамовники",
        "58432bb44eb9af41847efc2b1e6220492b68e3a35eee3ace938bad685178347c",
    ),
    "basmanny": (
        2162195, "Басманный район",
        "7076a1af1711e4d3be049c6a14831f8bcb0ee2f20350abd629d6395ea0783a85",
    ),
}
DOWNLOAD_OPTIONS = {
    "network_type": "drive",
    "simplify": False,
    "retain_all": True,
    "truncate_by_edge": False,
}


def read_boundary(path, expected):
    osm_id, name, expected_sha = expected
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected_sha:
        raise ValueError(f"{path}: SHA-256 {digest} не совпадает с ожидаемой {expected_sha}")
    document = json.loads(payload, parse_float=Decimal)
    features = document.get("features") if isinstance(document, dict) else None
    if not isinstance(features, list) or len(features) != 1 or document.get("type") != "FeatureCollection":
        raise ValueError(f"{path}: ожидается GeoJSON с одним объектом")
    feature = features[0]
    if not isinstance(feature, dict) or feature.get("type") != "Feature" or not isinstance(feature.get("properties"), dict):
        raise ValueError(f"{path}: ожидается Feature со свойствами административной границы")
    properties = feature["properties"]
    for field, value in {"osm_type": "relation", "osm_id": osm_id, "name": name}.items():
        if properties.get(field) != value:
            raise ValueError(f"{path}: ожидается {field}={value!r}, получено {properties.get(field)!r}")
    frame = gpd.read_file(BytesIO(payload))
    if frame.crs is None or not frame.crs.equals(CRS.from_user_input(SOURCE_CRS), ignore_axis_order=True):
        raise ValueError(f"{path}: ожидается CRS {SOURCE_CRS}, получена {frame.crs}")
    polygon = frame.geometry.iloc[0] if len(frame) == 1 else None
    if polygon is None or polygon.geom_type not in {"Polygon", "MultiPolygon"} or polygon.is_empty or not polygon.is_valid:
        raise ValueError(f"{path}: ожидается непустой валидный Polygon или MultiPolygon")
    coordinates = feature["geometry"]["coordinates"]
    polygons = [coordinates] if feature["geometry"]["type"] == "Polygon" else coordinates
    if any(Decimal(str(float(value))) != value
           for rings in polygons for ring in rings for point in ring for value in point):
        raise ValueError(f"{path}: при чтении координат границы теряются десятичные разряды")
    try:
        retrieved_at = properties["retrieved_at_utc"]
        if datetime.fromisoformat(retrieved_at).utcoffset() != timedelta(0):
            raise ValueError("ожидается UTC")
        query_url = properties["query_url"]
        if not isinstance(query_url, str) or not query_url:
            raise ValueError("нет URL запроса границы")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: нет корректного времени или URL получения границы") from error
    return polygon, {
        "osm_id": osm_id,
        "osm_type": "relation",
        "name": name,
        "sha256": digest,
        "crs": SOURCE_CRS,
        "retrieved_at_utc": retrieved_at,
        "query_url": query_url,
    }


def acquisition_area(polygon):
    # Запас нужен для сбора геометрии дорог за границей района.
    projected, crs = ox.projection.project_geometry(polygon, crs=SOURCE_CRS, to_crs=METRIC_CRS)
    west, south, east, north = projected.bounds
    margin = ACQUISITION_MARGIN_M
    extent, _ = ox.projection.project_geometry(
        box(west - margin, south - margin, east + margin, north + margin),
        crs=crs, to_crs=SOURCE_CRS,
    )
    area = extent.envelope
    if not area.contains_properly(polygon):
        raise ValueError("Граница района должна целиком лежать внутри области получения дорог")
    return area


def download_directed(area):
    # OSMnx 2.2.0 не сохраняет тексты запросов Overpass в графе.
    request = _overpass._overpass_request
    queries = {}

    def record_request(data):
        response = request(data)
        queries[data["data"]] = (response.get("osm3s") or {}).get("timestamp_osm_base")
        return response

    use_cache = ox.settings.use_cache
    ox.settings.use_cache = False
    _overpass._overpass_request = record_request
    try:
        downloaded = ox.graph_from_polygon(area, **DOWNLOAD_OPTIONS)
        retrieved_at = datetime.now(timezone.utc).isoformat()
    finally:
        _overpass._overpass_request = request
        ox.settings.use_cache = use_cache
    if not queries:
        raise RuntimeError("OSMnx не передал ни одного запроса Overpass для этой выгрузки")
    return downloaded, {
        "retrieved_at_utc": retrieved_at,
        "endpoint": ox.settings.overpass_url.rstrip("/") + "/interpreter",
        "acquisition_area": {
            "scope": "expanded_rectangle",
            "margin_m": ACQUISITION_MARGIN_M,
            "bounds": list(area.bounds),
            "crs": SOURCE_CRS,
        },
        "parameters": {
            **DOWNLOAD_OPTIONS, "custom_filter": None, "use_cache": False, "remove_rings": False,
        },
        "requests": [
            {"query": query, "osm_base_timestamp_utc": timestamp}
            for query, timestamp in queries.items()
        ],
        "before_simplification": graph_statistics(downloaded),
    }


def output_paths(root, slug):
    raw = root / "data/raw"
    processed = root / "data/processed"
    return {
        "directed": raw / f"{slug}_directed.graphml",
        "all_edges": processed / f"{slug}_all_edges.graphml",
        "main": processed / f"{slug}.graphml",
        "metadata": processed / f"{slug}_metadata.json",
    }


def stage_graph(graph, path):
    save_road_graphml(graph, filepath=path)
    loaded = load_road_graphml(path)
    if (
        type(loaded) is not type(graph)
        or loaded.nodes != graph.nodes
        or loaded.number_of_edges() != graph.number_of_edges()
        or not same_attributes(graph.graph, loaded.graph)
        or not all(same_attributes(data, loaded.nodes[node]) for node, data in graph.nodes(data=True))
        or not all(
            loaded.has_edge(u, v, key)
            and same_attributes(data, loaded.edges[u, v, key])
            for u, v, key, data in graph.edges(keys=True, data=True)
        )
    ):
        raise ValueError(f"GraphML не прошел проверку после записи: {path.name}")


def publish_results(root, staging, results):
    published = []

    def publish(staged, target):
        # Жесткая ссылка делает готовый файл доступным по итоговому пути без перезаписи.
        os.link(staged, target)
        published.append((staged, target))

    try:
        for paths, metadata in results:
            for kind in metadata["graphs"]:
                target = paths[kind]
                publish(staging / target.name, target)

        for paths, metadata in results:
            for kind, stats in metadata["graphs"].items():
                target = paths[kind]
                stats["path"] = target.relative_to(root).as_posix()
                stats["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            target = paths["metadata"]
            staged = staging / target.name
            staged.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            publish(staged, target)
    except BaseException:
        for staged, target in reversed(published):
            # Удаляем только файлы, которые записал этот запуск.
            with suppress(FileNotFoundError):
                if staged.samefile(target) and not target.is_symlink():
                    target.unlink()
        raise


def _validate_configuration(districts, specs):
    if not isinstance(districts, list) or not districts:
        raise ValueError("В конфигурации нужен непустой список districts")
    slugs = set()
    for district in districts:
        if not isinstance(district, dict):
            raise ValueError("Каждый район должен быть таблицей с полями district.slug и district.name")
        slug = district.get("slug")
        name = district.get("name")
        if not isinstance(slug, str) or slug not in specs or slug in slugs:
            raise ValueError(f"district.slug должен указывать на известный район без повторов: {slug!r}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Для района {slug} нужно непустое поле district.name")
        slugs.add(slug)

    for key, expected in (
        ("network_type", "drive"), ("simplify", False),
        ("retain_all", True), ("truncate_by_edge", False),
    ):
        value = DOWNLOAD_OPTIONS.get(key)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"Для получения дорог нужен параметр {key}={expected!r}")
    for value, expected, label in (
        (SOURCE_CRS, 4326, "исходных полигонов"),
        (ox.settings.default_crs, 4326, "исходных дорог"),
        (METRIC_CRS, 32637, "измерения длины"),
    ):
        error_text = f"CRS {label} должна быть EPSG:{expected}: {value!r}"
        try:
            matches = CRS.from_user_input(value).equals(CRS.from_epsg(expected), ignore_axis_order=True)
        except (CRSError, TypeError, ValueError) as error:
            raise ValueError(error_text) from error
        if not matches:
            raise ValueError(error_text)


def _preflight(root, districts, boundary_specs=None):
    specs = BOUNDARIES | (boundary_specs or {})
    _validate_configuration(districts, specs)
    # Проверяем оба района, даже если в конфигурации выбран один.
    paths_by_slug = {slug: output_paths(root, slug) for slug in specs}
    for slug, paths in paths_by_slug.items():
        for kind in ("directed", "all_edges", "main", "metadata"):
            path = paths.get(kind)
            if not isinstance(path, Path):
                raise ValueError(f"Для района {slug} нужен выходной путь {kind}")
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Итоговый файл уже существует: {path}")

    boundaries = {}
    for district in districts:
        slug = district["slug"]
        expected = specs[slug]
        if not isinstance(expected, tuple) or len(expected) != 3:
            raise ValueError(f"Для {slug} нужны OSM ID, название и SHA-256 границы")
        osm_id, name, digest = expected
        if (
            type(osm_id) is not int or osm_id <= 0 or not isinstance(name, str) or not name.strip()
            or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError(f"Для {slug} нужны корректные OSM ID, название и SHA-256 границы")
        path = root / "data/raw" / f"{slug}.geojson"
        polygon, metadata = read_boundary(path, expected)
        metadata["path"] = path.relative_to(root).as_posix()
        boundaries[slug] = polygon, metadata, acquisition_area(polygon)
    return paths_by_slug, boundaries


def build_snapshots(root, districts, boundary_specs=None, downloader=None):
    paths_by_slug, boundaries = _preflight(root, districts, boundary_specs)
    versions = {"python": platform.python_version()}
    versions.update({name: version(name) for name in ("osmnx", "networkx", "geopandas", "shapely", "pyproj")})
    (root / "data/processed").mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root / "data", prefix=".road-graphs-") as directory:
        staging = Path(directory)
        results = []
        for district in districts:
            slug = district["slug"]
            paths = paths_by_slug[slug]
            polygon, boundary, area = boundaries[slug]
            directed, download = (downloader or download_directed)(area)
            stage_graph(directed, staging / paths["directed"].name)
            clipped, node_clipping = simplify_and_clip(
                directed, polygon, boundary["crs"], ox.simplification.simplify_graph,
            )
            all_edges, main, diagnostics = prepare_graphs(
                clipped, polygon, boundary_crs=boundary["crs"], source_directed=directed,
                excluded_sources=(
                    source for edge in node_clipping["removed_edges"] for source in edge["source_edges"]
                ),
            )
            diagnostics["after_simplification"] = node_clipping["before"]
            diagnostics["node_clipping"] = node_clipping
            graphs = {"directed": directed, "all_edges": all_edges, "main": main}
            stage_graph(all_edges, staging / paths["all_edges"].name)
            stage_graph(main, staging / paths["main"].name)
            results.append((paths, {
                "district": {"slug": slug, "name": district["name"]},
                "boundary": boundary,
                "download": download,
                "versions": versions,
                "graphs": {kind: graph_statistics(graph) for kind, graph in graphs.items()},
                "preparation": diagnostics,
                "attribution": "© OpenStreetMap contributors",
            }))

        publish_results(root, staging, results)
    return [paths["metadata"] for paths, _ in results]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.toml")
    args = parser.parse_args()
    try:
        config = tomllib.loads(args.config.read_text(encoding="utf-8"))
        paths = build_snapshots(ROOT, config.get("districts"))
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    for path in paths:
        print(f"Графы сохранены. Метаданные — {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
