"""Топологическая доступность фиксированных точек пешком и с метро."""

from collections import defaultdict
from collections.abc import Iterable
from math import comb

import networkx as nx


def reachable_pairs(graph, points):
    """Число неупорядоченных пар разных исследуемых точек с доступным путем."""
    points = set(points)
    if graph.is_directed() or len(points) < 2 or not points <= graph.nodes:
        raise ValueError("Нужен неориентированный граф со всеми исследуемыми точками")
    return sum(comb(len(component & points), 2) for component in nx.connected_components(graph))


def compare_access(walk, rail, approaches, points, closed: Iterable):
    """Одинаковое пешее состояние в обоих вариантах, пересадки заданы в rail."""
    points = set(points)
    if rail.is_directed() or set(walk) & set(rail):
        raise ValueError("Вершины пешего и железнодорожного слоев должны различаться")
    pedestrian = walk.copy()
    for edge in closed:
        if len(edge) != (3 if walk.is_multigraph() else 2) or not pedestrian.has_edge(*edge):
            raise ValueError(f"Нет указанного пешего участка: {edge}")
        pedestrian.remove_edge(*edge)
    walk_pairs = reachable_pairs(pedestrian, points)
    combined = pedestrian.copy()
    combined.add_nodes_from(rail.nodes)
    combined.add_edges_from(rail.edges())
    for entrance, station in approaches:
        if entrance not in walk or station not in rail:
            raise ValueError("Подход должен связывать известный вход с известной станцией")
        combined.add_edge(entrance, station)
    metro_pairs = reachable_pairs(combined, points)
    total = comb(len(points), 2)
    return dict(points=len(points), total_pairs=total, walk_pairs=walk_pairs, metro_pairs=metro_pairs,
                restored_pairs=metro_pairs - walk_pairs, walk_access=walk_pairs / total,
                metro_access=metro_pairs / total)


def transit_graph(data, transfer_groups):
    relations = data["relations"]
    areas = {key: record for key, record in relations.items()
             if record["tags"].get("public_transport") == "stop_area"}
    stops, entrances = defaultdict(set), defaultdict(set)
    for area, record in areas.items():
        for member in record["members"]:
            if member["type"] != "node":
                continue
            node = member["ref"]
            if member["role"] in ("stop", "stop_entry_only", "stop_exit_only"):
                stops[node].add(area)
            if node in data["entrances"]:
                entrances[int(node)].add(area)
    rail = nx.Graph()
    route_ids = []
    for relation, record in relations.items():
        if record["tags"].get("route") != "subway":
            continue
        route_ids.append(relation)
        route = [stops[m["ref"]] for m in record["members"]
                 if m["type"] == "node" and m["role"] in ("stop", "stop_entry_only", "stop_exit_only")]
        for a, b in zip(route, route[1:]):
            if len(a) == len(b) == 1 and a != b:
                rail.add_edge(next(iter(a)), next(iter(b)), kind="ride")
    used_groups = []
    for key in transfer_groups:
        record = relations.get(key)
        if record is None:
            continue
        if record["tags"].get("public_transport") != "stop_area_group":
            raise ValueError(f"{key}: ожидается группа пересадок")
        stations = sorted({m["ref"] for m in record["members"]
                           if m["type"] == "relation" and m["ref"] in rail})
        if len(stations) > 1:
            used_groups.append(key)
            rail.add_edges_from(((stations[0], station) for station in stations[1:]), kind="transfer")
    return rail, entrances, route_ids, used_groups
