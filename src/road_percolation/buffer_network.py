"""Расширенная сеть из того же направленного снимка, с проверкой единиц закрытия."""

from math import hypot, isclose, isfinite

import networkx as nx

from .boundary import internal_component_sizes
from .road_graphs import _project_geometry, _road_lines, to_undirected
from .simulation import edge_ids


def edge_identity(edge):
    return frozenset(edge[:2]), edge[2:]


def build_buffer_network(main, directed, polygon, acquisition_area, buffer_m):
    """polygon и acquisition_area заданы в метрической CRS рабочего графа."""
    from pyproj import Transformer

    if not isfinite(buffer_m) or buffer_m <= 0 or main.is_directed() or not directed.is_directed():
        raise ValueError("Нужны положительный буфер, MAIN и исходный направленный граф")
    buffer = polygon.buffer(buffer_m)
    if not acquisition_area.covers(buffer):
        raise ValueError(f"Исходная область не покрывает буфер: {buffer.difference(acquisition_area).area} м²")
    raw = directed.copy()
    for edge, attrs, geometry, _ in _road_lines(raw):
        attrs.update(geometry=geometry, source_edges=[edge])
    physical, pairing = to_undirected(raw)
    # MAIN может хранить встречные исходные дуги как разные модельные рёбра.
    # Их нельзя объединить только в расширенной модели: изменится единица закрытия.
    source_owner = {tuple(source): edge for edge in edge_ids(main)
                    for source in main.get_edge_data(*edge)["source_edges"]}
    separated = 0
    for edge in list(edge_ids(physical)):
        attrs = physical.get_edge_data(*edge)
        owner_groups = {}
        for source in attrs["source_edges"]:
            owner_groups.setdefault(source_owner.get(tuple(source)), []).append(source)
        if len(owner_groups) < 2:
            continue
        if None in owner_groups:
            raise ValueError("Встречная копия закрываемого сегмента осталась вне MAIN")
        saved = dict(attrs)
        physical.remove_edge(*edge)
        for sources in owner_groups.values():
            physical.add_edge(*edge[:2], **dict(saved, source_edges=sources))
        separated += 1
    project = Transformer.from_crs(directed.graph["crs"], main.graph["crs"], always_xy=True).transform
    for _, attrs in physical.nodes(data=True):
        attrs["x"], attrs["y"] = project(attrs["x"], attrs["y"])
    for _, _, _, attrs in physical.edges(keys=True, data=True):
        attrs["geometry"] = _project_geometry(attrs["geometry"], project)
    physical.graph["crs"] = main.graph["crs"]
    outside = [edge for edge in edge_ids(physical)
               if not buffer.covers(physical.get_edge_data(*edge)["geometry"])]
    physical.remove_edges_from(outside)
    # Изоляты MAIN остаются измеряемыми, даже если рядом нет доступных дорог.
    physical.remove_nodes_from([node for node in list(nx.isolates(physical)) if node not in main])
    if not set(main) <= set(physical):
        raise ValueError("Расширенная сеть потеряла исходные внутренние вершины")
    for node, attrs in main.nodes(data=True):
        if hypot(attrs["x"] - physical.nodes[node]["x"], attrs["y"] - physical.nodes[node]["y"]) > 1e-6:
            raise ValueError("Координаты внутренних вершин не совпадают со снимком")
    by_source = {}
    for edge in edge_ids(physical):
        for source in physical.get_edge_data(*edge)["source_edges"]:
            source = tuple(source)
            if source in by_source:
                raise ValueError("Исходный направленный сегмент использован дважды")
            by_source[source] = edge
    mapping, used, audit, interior_owner = {}, {}, [], {}
    for edge in edge_ids(main):
        attrs = main.get_edge_data(*edge)
        sources = {tuple(source) for source in attrs["source_edges"]}
        if not sources or not sources <= by_source.keys():
            raise ValueError(f"Для участка {edge} нет всех исходных сегментов в буфере")
        segments = list(dict.fromkeys(by_source[tuple(source)] for source in attrs["source_edges"]))
        aliases = {tuple(source) for segment in segments
                   for source in physical.get_edge_data(*segment)["source_edges"]}
        if aliases != sources:
            raise ValueError(f"Встречные направления участка {edge} сопоставлены неоднозначно")
        for segment in segments:
            identity = edge_identity(segment)
            if identity in used:
                raise ValueError(f"Два участка MAIN используют один физический сегмент: {edge}, {used[identity]}")
            used[identity] = edge
        path = physical.edge_subgraph(segments)
        u, v = edge[:2]
        if (not nx.is_connected(path) or path.degree(u) != 1 or path.degree(v) != 1
                or any(degree != 2 for node, degree in path.degree() if node not in (u, v))
                or (set(path) & set(main)) != {u, v}):
            raise ValueError(f"Сегменты не образуют путь между концами участка MAIN: {edge}")
        for node in set(path) - {u, v}:
            if node in interior_owner:
                raise ValueError("Участки MAIN пересекаются в неучтённой внутренней вершине")
            interior_owner[node] = edge
        length = sum(physical.get_edge_data(*segment)["length"] for segment in segments)
        if not isclose(length, attrs["length"], rel_tol=1e-12, abs_tol=1e-6):
            raise ValueError(f"Не совпадает длина участка MAIN: {edge}")
        mapping[edge] = segments
        audit.append(dict(main_edge=edge, raw_segments=segments, directed_source_edges=sorted(sources),
                          length_m=length))
    restricted = physical.edge_subgraph([segment for segments in mapping.values() for segment in segments]).copy()
    restricted.add_nodes_from(main.nodes(data=True))
    internal = set(main)
    partitions = {frozenset(component & internal) for component in nx.connected_components(restricted)
                  if component & internal}
    if partitions != set(map(frozenset, nx.connected_components(main))):
        raise ValueError("Подстановка исходных сегментов изменила связность MAIN")
    diagnostics = dict(
        buffer_m=buffer_m, main_nodes=len(main), main_edges=main.number_of_edges(),
        expanded_nodes=len(physical), expanded_edges=physical.number_of_edges(),
        mapped_segments=len(used), permanently_open_segments=physical.number_of_edges() - len(used),
        edges_excluded_at_buffer_boundary=len(outside), coverage_outside_area_m2=0.0,
        opposite_pairs_kept_separate_to_match_main=separated,
        initial_internal_component_sizes=internal_component_sizes(physical, main),
        pairing=pairing, mapping=audit,
    )
    return physical, buffer, mapping, diagnostics
