"""Связность исходных внутренних вершин при доступных внешних дорогах."""

from fractions import Fraction
from math import floor, isfinite

import networkx as nx

from .simulation import edge_ids


def internal_component_sizes(graph, internal_nodes):
    """Пути проходят по всему графу, размер компоненты измеряется по внутренним вершинам."""
    internal = set(internal_nodes)
    if graph.is_directed() or not internal or not internal <= graph.nodes:
        raise ValueError("Нужен неориентированный граф со всеми исходными внутренними вершинами")
    sizes = [len(component & internal) for component in nx.connected_components(graph)]
    return sorted((size for size in sizes if size), reverse=True)


def _edge_identity(edge):
    return frozenset(edge[:2]), edge[2:]


def _expand_closure_order(main, expanded, order, segments_by_edge):
    main_ids = {_edge_identity(edge) for edge in edge_ids(main)}
    order_ids = [_edge_identity(edge) for edge in order]
    if not main_ids or set(order_ids) != main_ids or len(order_ids) != len(main_ids):
        raise ValueError("Порядок должен содержать каждое ребро MAIN ровно один раз")
    expanded_ids = {_edge_identity(edge): edge for edge in edge_ids(expanded)}
    mapped = {}
    used = set()
    for edge, segments in segments_by_edge.items():
        identity = _edge_identity(edge)
        segment_ids = [_edge_identity(segment) for segment in segments]
        if (
            identity not in main_ids or identity in mapped or not segment_ids
            or len(set(segment_ids)) != len(segment_ids)
            or any(segment not in expanded_ids or segment in used for segment in segment_ids)
        ):
            raise ValueError(f"Недопустимое или неоднозначное соответствие сегментов: {edge}")
        mapped[identity] = [expanded_ids[segment] for segment in segment_ids]
        used.update(segment_ids)
    if mapped.keys() != main_ids:
        raise ValueError("Для каждого ребра MAIN требуется соответствие сегментов")
    return [mapped[identity] for identity in order_ids]


def expanded_curve(main, expanded, order, fractions, segments_by_edge):
    """Закрывает только сегменты из проверенного соответствия с участками MAIN."""
    groups = _expand_closure_order(main, expanded, order, segments_by_edge)
    qs = list(fractions)
    if not qs or any(not isfinite(q) or not 0 <= q <= 1 for q in qs) or qs != sorted(qs):
        raise ValueError("Доли должны быть конечными и не убывать от 0 до 1")
    internal = set(main)
    n0, m0 = len(internal), len(groups)
    current = expanded.copy()
    removed = 0
    rows = []
    for requested in qs:
        count = floor(Fraction(str(requested)) * m0)
        for group in groups[removed:count]:
            for segment in group:
                current.remove_edge(*segment)
        removed = count
        sizes = internal_component_sizes(current, internal)
        rows.append({
            "q_requested": requested,
            "q": count / m0,
            "removed_edges": count,
            "s1": sizes[0] / n0,
            "s2": (sizes[1] if len(sizes) > 1 else 0) / n0,
            "components": len(sizes),
        })
    return rows
