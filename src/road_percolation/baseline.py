"""Measure and draw the initial connectivity of a prepared road graph."""

from colorsys import hsv_to_rgb
import math
from numbers import Real

import networkx as nx


def _is_finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def analyze_connectivity(graph):
    """Return baseline metrics and components ranked by size, then by smallest node ID."""
    if graph.is_directed() or not graph.is_multigraph() or not graph.number_of_nodes():
        raise ValueError("ожидается непустой неориентированный MultiGraph")

    lengths = []
    for u, v, key, data in graph.edges(keys=True, data=True):
        length = data.get("length")
        if not _is_finite_number(length) or length < 0:
            raise ValueError(f"у ребра {(u, v, key)} некорректная длина length: {length!r}")
        lengths.append(length)

    components = sorted(nx.connected_components(graph), key=lambda nodes: (-len(nodes), min(nodes)))
    sizes = [len(nodes) for nodes in components]
    n0 = graph.number_of_nodes()
    total_length = math.fsum(lengths)
    largest = sizes[0]
    second = sizes[1] if len(sizes) > 1 else 0
    return {
        "N0": n0,
        "M0": graph.number_of_edges(),
        "total_length_m": total_length,
        "total_length_km": total_length / 1000,
        "component_count": len(components),
        "isolated_nodes": nx.number_of_isolates(graph),
        "largest_component_nodes": largest,
        "second_component_nodes": second,
        "S1_0": largest / n0,
        "S2_0": second / n0,
        "component_sizes": sizes,
    }, components


def validate_map_data(graph):
    """Check that the stored node coordinates and road lines can be plotted as-is."""
    from pyproj import CRS
    from pyproj.exceptions import CRSError
    from shapely.geometry import LineString

    from road_percolation.road_graphs import METRIC_CRS

    value = graph.graph.get("crs")
    try:
        crs = CRS.from_user_input(value)
    except (CRSError, TypeError, ValueError) as error:
        raise ValueError(f"некорректная CRS графа: {value!r}") from error
    if not crs.equals(CRS.from_user_input(METRIC_CRS), ignore_axis_order=True):
        raise ValueError(f"ожидается CRS {METRIC_CRS}, получена {value!r}")

    for node, data in graph.nodes(data=True):
        if not all(_is_finite_number(data.get(axis)) for axis in ("x", "y")):
            raise ValueError(f"у вершины {node} нет корректных координат x/y")
    for u, v, key, data in graph.edges(keys=True, data=True):
        geometry = data.get("geometry")
        if not isinstance(geometry, LineString) or geometry.is_empty or not geometry.is_valid:
            raise ValueError(f"у ребра {(u, v, key)} нет корректной геометрии LineString")


def component_map(graph, components, metrics, district_name):
    """Build a map figure from the validated ALL_EDGES snapshot."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    colors = ("#1d6a91", "#bc410e", "#00795c", "#823b96", "#7c6100", "#233e70")
    if len(components) > len(colors):
        colors = [hsv_to_rgb(index / len(components), 0.87, 0.68) for index in range(len(components))]

    extra_legend_height = 0.25 * ((len(components) - 1) // 4)
    height = 8 + extra_legend_height
    figure = Figure(figsize=(9, height), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.set_facecolor("#f5f7f8")
    axes.set_axisbelow(True)
    axes.grid(color="#dce3e8", linewidth=0.6)
    handles = []
    for rank, (nodes, color) in enumerate(zip(components, colors), start=1):
        edges = graph.subgraph(nodes).edges(keys=True, data="geometry")
        lines = [[point[:2] for point in geometry.coords] for _, _, _, geometry in edges]
        label = f"Компонента {rank} ({len(nodes)} верш.)"
        if lines:
            axes.add_collection(LineCollection(lines, colors=[color], linewidths=1.2 if rank == 1 else 2, zorder=2))
            handles.append(Line2D([], [], color=color, linewidth=2, label=label))
        else:
            node, = nodes
            axes.scatter(graph.nodes[node]["x"], graph.nodes[node]["y"], color=[color], s=23, zorder=3)
            handles.append(Line2D([], [], color=color, marker="o", linestyle="none", label=label))

    axes.autoscale()
    axes.margins(0.06)
    axes.set_aspect("equal", adjustable="box")
    axes.ticklabel_format(style="plain", useOffset=False)
    axes.tick_params(labelsize=8)
    axes.set_xlabel("Восточная координата, м")
    axes.set_ylabel("Северная координата, м")
    figure.suptitle(district_name, fontsize=21, fontweight="bold", x=0.1, ha="left", y=1 - 0.16 / height)
    figure.text(0.1, 1 - 0.52 / height, "Исходные компоненты дорожной сети · ALL_EDGES", fontsize=11)
    figure.text(
        0.1, 1 - 0.78 / height,
        f"N₀ {metrics['N0']}  ·  M₀ {metrics['M0']}  ·  {metrics['total_length_km']:.3f} км"
        f"  ·  Компонент {metrics['component_count']}  ·  S₁(0) {metrics['S1_0']:.2%}",
        fontsize=10,
    )
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 1.04 / height), ncols=4,
                  fontsize=8, frameon=False)
    figure.text(0.1, 0.2 / height, "© OpenStreetMap contributors · openstreetmap.org/copyright", fontsize=8)
    figure.text(0.9, 0.2 / height, "WGS 84 / UTM 37N · EPSG:32637", fontsize=8, ha="right")
    figure.subplots_adjust(left=0.13, right=0.97, bottom=0.88 / height,
                           top=1 - (1.44 + extra_legend_height) / height)
    return figure
