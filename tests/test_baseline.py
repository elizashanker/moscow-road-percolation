import csv
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import networkx as nx

from road_percolation.baseline import analyze_connectivity, component_map, validate_map_data
from scripts.build_baseline import build_baseline


class BaselineMetricsTests(unittest.TestCase):
    def test_metrics_count_parallel_edges_and_isolates(self):
        graph = nx.MultiGraph()
        graph.add_edge(1, 2, key=10, length=2.5)
        graph.add_edge(1, 2, key=11, length=3.125)
        graph.add_edge(2, 3, length=4)
        graph.add_edge(4, 5, length=7)
        graph.add_node(6)
        original_edges = list(graph.edges(keys=True, data="length"))

        metrics, components = analyze_connectivity(graph)

        self.assertEqual(metrics, {
            "N0": 6, "M0": 4, "total_length_m": 16.625, "total_length_km": 0.016625,
            "component_count": 3, "isolated_nodes": 1, "largest_component_nodes": 3,
            "second_component_nodes": 2, "S1_0": 3 / 6, "S2_0": 2 / 6, "component_sizes": [3, 2, 1],
        })
        self.assertEqual(components, [{1, 2, 3}, {4, 5}, {6}])
        self.assertEqual(list(graph.edges(keys=True, data="length")), original_edges)

    def test_no_second_component_and_no_roads(self):
        graph = nx.MultiGraph()
        graph.add_node(1)
        metrics, _ = analyze_connectivity(graph)
        self.assertEqual((metrics["S1_0"], metrics["S2_0"]), (1.0, 0.0))
        self.assertEqual((metrics["M0"], metrics["total_length_m"]), (0, 0.0))

        graph.add_node(2)
        metrics, _ = analyze_connectivity(graph)
        self.assertEqual(metrics["component_sizes"], [1, 1])
        self.assertEqual((metrics["S1_0"], metrics["S2_0"]), (0.5, 0.5))

    def test_rejects_invalid_graph_and_edge_lengths(self):
        for graph in (nx.MultiGraph(), nx.MultiDiGraph([(1, 2)]), nx.Graph([(1, 2)])):
            with self.subTest(graph=graph), self.assertRaisesRegex(ValueError, "MultiGraph"):
                analyze_connectivity(graph)
        for attrs in ({}, {"length": "2"}, {"length": True}, {"length": -1},
                      {"length": float("inf")}, {"length": float("nan")}):
            with self.subTest(attrs=attrs), self.assertRaisesRegex(ValueError, r"\(1, 2, 7\).*length"):
                graph = nx.MultiGraph()
                graph.add_edge(1, 2, key=7, **attrs)
                analyze_connectivity(graph)


@unittest.skipUnless(find_spec("osmnx") is not None, "требуются зависимости [geo]")
class BaselineReportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.processed = self.root / "data/processed"
        self.processed.mkdir(parents=True)
        self.config = Path(__file__).resolve().parents[1] / "configs/experiment.toml"

    def _graph(self):
        from shapely.geometry import LineString

        graph = nx.MultiGraph(crs="EPSG:32637")
        for node, x, y in ((1, 0, 0), (2, 20, 0), (3, 30, 0), (4, 0, 20), (5, 20, 20), (6, 30, 20)):
            graph.add_node(node, x=x, y=y)
        for u, v, key, coordinates in (
            (1, 2, 0, [(0, 0), (20, 0)]),
            (1, 2, 1, [(0, 0), (10, 5), (20, 0)]),
            (2, 3, 0, [(20, 0), (30, 0)]),
            (4, 5, 0, [(0, 20), (20, 20)]),
        ):
            graph.add_edge(u, v, key=key, geometry=LineString(coordinates), length=5 + key)
        return graph

    def _write_snapshots(self):
        from road_percolation.road_graphml import save_road_graphml

        all_edges = self._graph()
        main = all_edges.copy()
        main.remove_edge(2, 3, key=0)
        for slug in ("khamovniki", "basmanny"):
            variants = {}
            for variant, suffix, graph in (
                ("all_edges", "_all_edges", all_edges),
                ("main", "", main if slug == "basmanny" else all_edges),
            ):
                path = self.processed / f"{slug}{suffix}.graphml"
                save_road_graphml(graph, path)
                variants[variant] = {"sha256": sha256(path.read_bytes()).hexdigest()}
            (self.processed / f"{slug}_metadata.json").write_text(
                json.dumps({"district": {"slug": slug}, "graphs": variants}), encoding="utf-8",
            )

    def test_map_draws_each_keyed_line_and_isolate(self):
        from matplotlib.collections import LineCollection, PathCollection

        graph = self._graph()
        graph.remove_edge(2, 3, key=0)
        metrics, components = analyze_connectivity(graph)
        self.assertEqual(components, [{1, 2}, {4, 5}, {3}, {6}])
        validate_map_data(graph)
        figure = component_map(graph, components, metrics, "Проверка")

        collections = figure.axes[0].collections
        lines = [collection for collection in collections if isinstance(collection, LineCollection)]
        points = [collection for collection in collections if isinstance(collection, PathCollection)]
        self.assertEqual([len(collection.get_segments()) for collection in lines], [2, 1])
        segments = [segment.tolist() for segment in lines[0].get_segments()]
        self.assertIn([[0, 0], [10, 5], [20, 0]], segments)
        self.assertEqual([collection.get_offsets().tolist() for collection in points], [[[30, 0]], [[30, 20]]])
        colors = [tuple(c.get_colors()[0]) for c in lines] + [tuple(c.get_facecolors()[0]) for c in points]
        self.assertEqual(len(set(colors)), len(components))

    def test_rejects_invalid_map_data(self):
        graph = self._graph()
        graph.graph["crs"] = "EPSG:4326"
        with self.assertRaisesRegex(ValueError, "EPSG:32637"):
            validate_map_data(graph)
        graph.graph["crs"] = "EPSG:32637"
        graph.nodes[6]["x"] = float("nan")
        with self.assertRaisesRegex(ValueError, "координат"):
            validate_map_data(graph)
        graph.nodes[6]["x"] = 30
        del graph.edges[1, 2, 1]["geometry"]
        with self.assertRaisesRegex(ValueError, r"\(1, 2, 1\).*LineString"):
            validate_map_data(graph)

    def test_builds_four_rows_and_two_pngs_without_changing_inputs(self):
        from matplotlib.image import imread

        self._write_snapshots()
        before = {path: path.read_bytes() for path in self.processed.iterdir()}
        with patch("scripts.build_baseline.component_map", wraps=component_map) as draw:
            table, khamovniki, basmanny = build_baseline(self.root, self.config)
        self.assertEqual([call.args[2]["M0"] for call in draw.call_args_list], [4, 4])

        with table.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([(row["district"], row["variant"]) for row in rows], [
            ("khamovniki", "ALL_EDGES"), ("khamovniki", "MAIN"), ("basmanny", "ALL_EDGES"), ("basmanny", "MAIN"),
        ])
        self.assertEqual([float(row["total_length_m"]) for row in rows], [21, 21, 21, 16])
        self.assertEqual([int(row["M0"]) for row in rows], [4, 4, 4, 3])
        self.assertEqual([int(row["excluded_boundary_edges"]) for row in rows], [0, 0, 0, 1])
        self.assertEqual(json.loads(rows[-1]["component_sizes"]), [2, 2, 1, 1])
        self.assertEqual(rows[-1]["graph_path"], "data/processed/basmanny.graphml")
        self.assertEqual([path.name for path in (khamovniki, basmanny)],
                         ["khamovniki_baseline.png", "basmanny_baseline.png"])
        for path in (khamovniki, basmanny):
            self.assertGreater(imread(path).shape[0], 100)
        self.assertEqual({path: path.read_bytes() for path in self.processed.iterdir()}, before)

    def test_missing_or_changed_input_does_not_publish_reports(self):
        self._write_snapshots()
        path = self.processed / "basmanny.graphml"
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "basmanny.graphml"):
            build_baseline(self.root, self.config)
        path.write_text("изменённый файл", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256.*basmanny.graphml"):
            build_baseline(self.root, self.config)
        self.assertFalse((self.root / "reports").exists())

    def test_restores_previous_reports_if_publication_fails(self):
        self._write_snapshots()
        reports = self.root / "reports"
        figure = reports / "figures/khamovniki_baseline.png"
        figure.parent.mkdir(parents=True)
        figure.write_bytes(b"previous figure")
        replace = Path.replace

        def fail_on_table(path, target):
            if target.name == "baseline.csv":
                raise OSError("ошибка записи таблицы")
            return replace(path, target)

        with patch.object(Path, "replace", fail_on_table), self.assertRaisesRegex(OSError, "таблицы"):
            build_baseline(self.root, self.config)
        self.assertEqual(figure.read_bytes(), b"previous figure")
        self.assertFalse((reports / "figures/basmanny_baseline.png").exists())
        self.assertFalse((reports / "tables/baseline.csv").exists())


if __name__ == "__main__":
    unittest.main()
