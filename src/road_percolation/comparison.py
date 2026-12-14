"""Сопоставление бюджетов перекрытия и исходной структуры сети."""

from bisect import bisect_right
from fractions import Fraction
from math import isfinite

import networkx as nx

from road_percolation.simulation import curve, edge_ids


def redundancy_metrics(graph):
    """Два пути считаются независимыми по рёбрам, а не по вершинам."""
    if graph.is_directed() or not len(graph):
        raise ValueError("Нужен непустой неориентированный граф")
    bridges = list(nx.bridges(graph))
    remaining = graph.copy()
    for u, v in bridges:
        if graph.is_multigraph():
            # Между концами моста ровно одно ребро. Параллельная пара — не мост.
            remaining.remove_edge(u, v, next(iter(graph[u][v])))
        else:
            remaining.remove_edge(u, v)
    blocks = sorted((len(c) for c in nx.connected_components(remaining)), reverse=True)
    components = sorted((len(c) for c in nx.connected_components(graph)), reverse=True)
    n, m = len(graph), graph.number_of_edges()
    return dict(nodes=n, edges=m, components=len(components), initial_s1=components[0] / n,
                initial_s2=(components[1] if len(components) > 1 else 0) / n,
                bridges=len(bridges), bridge_fraction=len(bridges) / m if m else 0,
                largest_bridge_free_block=blocks[0], largest_bridge_free_fraction=blocks[0] / n,
                two_edge_disjoint_pair_fraction=(sum(s * (s - 1) for s in blocks) / (n * (n - 1))
                                                if n > 1 else 0))


def length_curve(graph, order, budgets):
    """Берёт максимум целых участков в данном порядке, не превышая лимит метров.

    Использует все рёбра порядка, а не редкую сетку сохранённых состояний.
    Дробное закрытие ребра и интерполяция связности не применяются.
    """
    budgets = list(budgets)
    if (not budgets or any(not isfinite(b) or not 0 <= b <= 1 for b in budgets)
            or budgets != sorted(set(budgets))):
        raise ValueError("Нужны уникальные возрастающие доли длины от 0 до 1")
    edges = edge_ids(graph)
    if not edges or len(order) != len(edges) or set(order) != set(edges):
        raise ValueError("Порядок должен содержать все участки ровно по одному разу")
    lengths = {edge: graph.get_edge_data(*edge).get("length") for edge in edges}
    if any(value is None or not isfinite(value) or value < 0 for value in lengths.values()):
        raise ValueError("Нужна конечная неотрицательная длина каждого участка")
    total = sum(lengths.values())
    if total <= 0:
        raise ValueError("Суммарная длина должна быть положительной")
    cumulative = [0.0]
    removed = 0.0
    for edge in order:
        removed += lengths[edge]
        cumulative.append(min(removed, total) / total)
    cumulative[-1] = 1.0
    counts = [bisect_right(cumulative, budget) - 1 for budget in budgets]
    rows = curve(graph, order, [Fraction(k, len(edges)) for k in counts])
    for budget, row in zip(budgets, rows, strict=True):
        row.pop("q_requested")
        yield dict(budget=budget, achieved_length_fraction=row["removed_length_fraction"],
                   length_fraction_gap=max(0.0, budget - row["removed_length_fraction"]), **row)


def bootstrap_trajectories(values, samples, rng):
    """Один набор весов на целую траекторию; интервалы поточечные."""
    import numpy as np
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all() or samples < 2:
        raise ValueError("Нужны минимум две конечные траектории и две бутстрэп-выборки")
    counts = rng.multinomial(len(values), np.full(len(values), 1 / len(values)), size=samples)
    boot = counts @ values / len(values)
    constant = np.all(values == values[0], axis=0)
    boot[:, constant] = values[0, constant]
    return boot
