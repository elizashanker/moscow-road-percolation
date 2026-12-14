"""Подготовка дорожных графов и проверка ребер у границы района."""

from collections import Counter, defaultdict
from decimal import Decimal
from itertools import chain
import math
from numbers import Integral

import networkx as nx
from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError
from shapely import LineString, MultiPoint, MultiPolygon, Polygon, get_coordinates, transform


METRIC_CRS = "EPSG:32637"


def _components(graph):
    if graph.is_directed():
        return nx.weakly_connected_components(graph)
    return nx.connected_components(graph)


def graph_statistics(graph):
    sizes = sorted(map(len, _components(graph)), reverse=True)
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "component_count": len(sizes),
        "component_sizes": sizes,
        "isolated_nodes": sum(1 for _ in nx.isolates(graph)),
        "crs": str(graph.graph["crs"]),
    }


def simplify_directed(graph, simplify_graph, *, keep_nodes=()):
    # Сохраняем концы параллельных ребер, чтобы OSMnx не оставил только одно.
    protected = graph.copy()
    marker = "_keep_road_vertex"
    for node in keep_nodes:
        protected.nodes[node][marker] = True
    for u, neighbors in graph.adjacency():
        for v, edges in neighbors.items():
            if len(edges) > 1:
                protected.nodes[u][marker] = True
                protected.nodes[v][marker] = True
    options = {"node_attrs_include": [marker], "remove_rings": False, "track_merged": True}
    simplified = simplify_graph(protected, **options)
    ring_nodes = _collapsed_ring_nodes(simplified)
    if ring_nodes:
        # Сохраняем все вершины цепочки, которую OSMnx свернул в петлю.
        for node in ring_nodes:
            protected.nodes[node][marker] = True
        simplified = simplify_graph(protected, **options)
        if _collapsed_ring_nodes(simplified):
            raise ValueError("Упрощение свернуло дорожное кольцо в петлю")
    for _, data in simplified.nodes(data=True):
        data.pop(marker, None)
    for u, v, key, data in simplified.edges(keys=True, data=True):
        merged = data.pop("merged_edges", None)
        if merged is None:
            data["source_edges"] = [(u, v, key)]
            continue
        sources = []
        for start, end in merged:
            keys = graph[start][end]
            if len(keys) != 1:
                raise ValueError(f"Нельзя однозначно найти исходное ребро {(start, end)}")
            sources.append((start, end, next(iter(keys))))
        data["source_edges"] = sources

    expected = {frozenset(nodes & simplified.nodes) for nodes in _components(graph)}
    actual = set(map(frozenset, _components(simplified)))
    if not simplified.nodes <= graph.nodes or expected != actual:
        raise ValueError("Упрощение изменило разбиение дорожной сети на компоненты")
    return simplified


def _collapsed_ring_nodes(graph):
    nodes = set()
    for _, _, data in nx.selfloop_edges(graph, data=True):
        merged = data.get("merged_edges", ())
        if len(merged) > 1:
            for start, end in merged:
                nodes.update((start, end))
    return nodes


def _pair_signature(u, v, data):
    osmid = data.get("osmid")
    ids = osmid if isinstance(osmid, (list, tuple)) else [osmid]
    geometry = data.get("geometry")
    if (
        u == v
        or not ids
        or not all(isinstance(value, Integral) and not isinstance(value, bool) and value > 0 for value in ids)
        or not isinstance(geometry, LineString)
        or geometry.is_empty
        or not geometry.is_valid
    ):
        return None
    coords = tuple(geometry.coords)
    if u > v:
        coords = coords[::-1]
    return min(u, v), max(u, v), tuple(sorted(set(ids))), coords


def to_undirected(graph):
    """Объединяем только однозначные встречные пары с той же геометрией и OSM ID."""
    groups = defaultdict(lambda: ([], []))
    for u, v, key, data in graph.edges(keys=True, data=True):
        candidate = data
        # OSMnx не записывает geometry у неупрощенного двухточечного сегмента.
        # Восстанавливаем только такой сегмент, не неизвестную сложную цепочку.
        sources = data.get("source_edges", [(u, v, key)])
        if data.get("geometry") is None and list(sources) == [(u, v, key)] and u != v:
            candidate = dict(data, geometry=LineString([_node_xy(graph, u), _node_xy(graph, v)]))
        signature = _pair_signature(u, v, candidate)
        if signature is not None:
            forward, reverse = groups[signature]
            direction = forward if u < v else reverse
            direction.append((u, v, key))

    sources_by_edge = {
        (u, v, key): data.get("source_edges", [(u, v, key)])
        for u, v, key, data in graph.edges(keys=True, data=True)
    }
    pairs = {}
    ambiguous = []
    for forward, reverse in groups.values():
        if len(forward) == len(reverse) == 1:
            pairs[forward[0]] = reverse[0]
        elif forward and reverse:
            ambiguous.append({
                "reason": "multiple_matching_opposite_edges",
                "forward": [source for edge in forward for source in sources_by_edge[edge]],
                "reverse": [source for edge in reverse for source in sources_by_edge[edge]],
            })

    reverse_edges = set(pairs.values())
    result = nx.MultiGraph()
    result.graph.update(graph.graph)
    result.add_nodes_from(graph.nodes(data=True))
    for u, v, key, data in graph.edges(keys=True, data=True):
        source = (u, v, key)
        if source in reverse_edges:
            continue
        sources = list(sources_by_edge[source])
        if source in pairs:
            sources.extend(sources_by_edge[pairs[source]])
        # По исходным ключам можно найти атрибуты каждого направления в directed GraphML.
        new_key = result.add_edge(u, v)
        result.edges[u, v, new_key].update(data, source_edges=sources)
    return result, {
        "merged_pairs": len(pairs),
        "unmatched_directed_edges": graph.number_of_edges() - 2 * len(pairs),
        "ambiguous_matches": len(ambiguous),
        "ambiguous_edge_groups": ambiguous,
    }


def _node_xy(graph, node):
    try:
        x = float(graph.nodes[node]["x"])
        y = float(graph.nodes[node]["y"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"У вершины {node} нет корректных координат") from error
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"У вершины {node} нет конечных координат")
    return x, y


def _project_geometry(geometry, project):
    def project_xy(coordinates):
        projected = coordinates.copy()
        projected[:, 0], projected[:, 1] = project(coordinates[:, 0], coordinates[:, 1], errcheck=True)
        return projected

    return transform(geometry, project_xy, include_z=geometry.has_z)


def _shared_crs(directed, boundary_crs):
    crs_values = ((directed.graph.get("crs"), "графа"), (boundary_crs, "границы"))
    resolved = []
    for value, name in crs_values:
        try:
            crs = CRS.from_user_input(value)
        except (CRSError, TypeError, ValueError) as error:
            raise ValueError(f"Неизвестная CRS {name}: {value!r}") from error
        if not (crs.is_geographic or crs.is_projected):
            raise ValueError(f"Для {name} нужна географическая или проекционная CRS: {crs}")
        resolved.append(crs)

    graph_crs, polygon_crs = resolved
    if not graph_crs.equals(polygon_crs, ignore_axis_order=True):
        raise ValueError(f"Для графа и границы нужна общая исходная CRS: {graph_crs} и {polygon_crs}")
    return graph_crs


def _remove_and_account_for_loops(all_edges, original, excluded_sources):
    loops = list(nx.selfloop_edges(all_edges, keys=True, data=True))
    removed = []
    for _, _, _, edge in loops:
        sources = edge["source_edges"]
        if len(sources) != 1:
            raise ValueError(f"Петля свернута из нескольких исходных ребер: {sources}")
        (u, v, key), = sources
        if u != v or not original.has_edge(u, v, key):
            raise ValueError(f"Петли {(u, v, key)} нет в исходном графе")
        source = original.edges[u, v, key]
        attributes = {name: source[name] for name in ("osmid", "length", "oneway", "reversed") if name in source}
        if source.get("geometry") is not None:
            attributes["geometry_wkt"] = source["geometry"].wkt
        removed.append({"edge": (u, v, key), "attributes": attributes})
    all_edges.remove_edges_from((u, v, key) for u, v, key, _ in loops)

    accounted = Counter(source for _, _, data in all_edges.edges(data=True) for source in data["source_edges"])
    accounted.update(row["edge"] for row in removed)
    accounted.update(excluded_sources)
    expected = Counter(iter(original.edges(keys=True)))
    if accounted != expected:
        missing = list((expected - accounted).elements())[:5]
        extra = list((accounted - expected).elements())[:5]
        raise ValueError(f"Нарушен учет исходных ребер. Отсутствуют {missing}, лишние или повторные {extra}")
    return removed


def prepare_graphs(directed, boundary, boundary_crs="EPSG:4326", *, source_directed=None, excluded_sources=()):
    source_crs = _shared_crs(directed, boundary_crs)
    if not isinstance(boundary, (Polygon, MultiPolygon)) or boundary.is_empty or not boundary.is_valid:
        raise ValueError("Граница в исходной CRS должна быть непустым валидным полигоном")

    original = directed if source_directed is None else source_directed
    all_edges, counts = to_undirected(directed)
    removed = _remove_and_account_for_loops(all_edges, original, excluded_sources)
    counts["removed_self_loops"] = len(removed)
    counts["removed_self_loop_edges"] = removed
    if (
        all_edges.nodes != directed.nodes
        or set(map(frozenset, _components(all_edges))) != set(map(frozenset, _components(directed)))
    ):
        raise ValueError("Преобразование изменило вершины или исходные компоненты")

    return _project_and_filter(all_edges, source_crs, boundary, counts)


def _road_lines(graph):
    roads = []
    for u, v, key, data in graph.edges(keys=True, data=True):
        geometry = data.get("geometry")
        if geometry is None:
            geometry = LineString([_node_xy(graph, u), _node_xy(graph, v)])
            geometry_source = "endpoints"
        else:
            geometry_source = "original"
        if (
            not isinstance(geometry, LineString)
            or geometry.is_empty
            or not geometry.is_valid
            or not math.isfinite(geometry.length)
            or geometry.length <= 0
        ):
            raise ValueError(f"У ребра {(u, v, key)} нет корректной линии для проверки границы")
        roads.append(((u, v, key), data, geometry, geometry_source))
    return roads


def _source_grid(polygon, geometries):
    # Берем все значащие десятичные разряды исходных XY, включая координаты дорог.
    digits = max(
        0,
        max(-Decimal(str(value)).normalize().as_tuple().exponent
            for geometry in chain((polygon,), geometries) for value in get_coordinates(geometry).flat),
    )
    scale = 10 ** digits
    origin = tuple(int(Decimal(str(value)).scaleb(digits)) for value in get_coordinates(polygon)[0])

    def normalize(coordinates):
        normalized = coordinates.copy()
        for i, point in enumerate(coordinates):
            for axis, value in enumerate(point):
                decimal = Decimal(str(value))
                integer = int(decimal.scaleb(digits))
                shifted = integer - origin[axis]
                if (
                    Decimal(integer).scaleb(-digits) != decimal
                    or abs(integer) > 2 ** 53
                    or abs(shifted) > 2 ** 53
                ):
                    raise ValueError(f"Координату {value} нельзя точно представить на общей десятичной сетке")
                normalized[i, axis] = shifted
        return normalized

    def restore(coordinates):
        return (coordinates + origin) / scale

    return digits, normalize, restore


def simplify_and_clip(directed, boundary, boundary_crs, simplify_graph):
    source_crs = _shared_crs(directed, boundary_crs)
    points = MultiPoint([_node_xy(directed, node) for node in directed])
    digits, normalize, _ = _source_grid(boundary, (points,))
    grid_boundary = transform(boundary, normalize)
    if not grid_boundary.is_valid:
        raise ValueError("Граница не прошла проверку на точной десятичной сетке")

    inside = set()
    on_boundary = set()
    for node, point in zip(directed, transform(points, normalize).geoms, strict=True):
        if grid_boundary.contains(point):
            inside.add(node)
        elif grid_boundary.covers(point):
            on_boundary.add(node)
    covered = inside | on_boundary
    if not covered:
        raise ValueError("Внутри района и на его границе нет дорожных узлов")

    # Оставляем узлы на контуре и внутренние концы дорог, пересекающих контур.
    keep_nodes = set(on_boundary)
    for u, v in directed.edges():
        if (u in covered) != (v in covered):
            keep_nodes.add(u if u in covered else v)
    simplified = simplify_directed(directed, simplify_graph, keep_nodes=keep_nodes)

    removed_nodes = sorted(set(simplified) - covered)
    removed_edges = [
        {
            "edge": (u, v, key),
            "source_edges": data["source_edges"],
            "outside_endpoints": sorted({u, v} - covered),
            "reason": "endpoint_outside_district",
        }
        for u, v, key, data in simplified.edges(keys=True, data=True)
        if u not in covered or v not in covered
    ]
    before = graph_statistics(simplified)
    simplified.remove_nodes_from(removed_nodes)
    return simplified, {
        "rule": {
            "predicate": "covers on the decimal grid of the original district polygon",
            "source_crs": source_crs.to_string(),
            "grid_decimal_places": digits,
        },
        "raw_outside_node_count": len(directed) - len(covered),
        "raw_boundary_node_count": len(on_boundary),
        "before": before,
        "after": graph_statistics(simplified),
        "removed_node_count": len(removed_nodes),
        "removed_nodes": removed_nodes,
        "removed_node_reason": "outside_district",
        "removed_edge_count": len(removed_edges),
        "removed_edges": removed_edges,
        "removed_source_edge_count": sum(len(edge["source_edges"]) for edge in removed_edges),
    }


def _project_and_filter(all_edges, source_crs, polygon, counts):
    project = Transformer.from_crs(source_crs, METRIC_CRS, always_xy=True).transform
    roads = _road_lines(all_edges)
    digits, normalize, restore = _source_grid(polygon, (geometry for _, _, geometry, _ in roads))
    grid_polygon = transform(polygon, normalize)
    if not grid_polygon.is_valid:
        raise ValueError("Граница не прошла проверку на точной десятичной сетке")

    outside_edges = []
    reconstructed_count = 0
    for edge, data, geometry, geometry_source in roads:
        grid_road = transform(geometry, normalize)
        outside_length = 0.0
        if not grid_polygon.covers(grid_road):
            outside = grid_road.difference(grid_polygon)
            outside_length = _project_geometry(transform(outside, restore), project).length
            if not math.isfinite(outside_length) or outside_length <= 0:
                raise ValueError(f"Нельзя надежно измерить внешнюю часть ребра {edge}")
        data["geometry"] = _project_geometry(geometry, project)
        data["geometry_source"] = geometry_source
        data["outside_length_m"] = outside_length
        reconstructed_count += geometry_source == "endpoints"
        if outside_length > 0:
            outside_edges.append({
                "edge": edge,
                "outside_length_m": outside_length,
                "geometry_source": geometry_source,
                "reason": "positive_outside_length",
            })

    for node, data in all_edges.nodes(data=True):
        x, y = project(*_node_xy(all_edges, node), errcheck=True)
        data.update(x=x, y=y)
    all_edges.graph["crs"] = METRIC_CRS
    main = all_edges.copy()
    main.remove_edges_from(row["edge"] for row in outside_edges)
    counts["boundary_edges"] = {
        "rule": {
            "exclusion": "exclude_edges_with_positive_outside_length",
            "classification": "covers and difference on the decimal grid of the common source CRS",
            "source_crs": source_crs.to_string(),
            "grid_decimal_places": digits,
            "measurement_crs": METRIC_CRS,
            "status": "provisional_pending_team_confirmation",
        },
        "excluded_edges": len(outside_edges),
        "outside_length_m": math.fsum(row["outside_length_m"] for row in outside_edges),
        "reconstructed_geometries": reconstructed_count,
        "excluded_reconstructed_geometries": sum(row["geometry_source"] == "endpoints" for row in outside_edges),
        "edges": outside_edges,
    }
    return all_edges, main, counts
