from copy import deepcopy
from fractions import Fraction
from math import nextafter
import unittest
from unittest.mock import patch

import networkx as nx

from road_percolation.simulation import curve, local_order, mean_curve, random_order, threshold_candidates
from road_percolation.simulation import sample_local_center


class LocalScenarioTests(unittest.TestCase):
    def test_ties_preserve_seeded_order_and_parallel_keys(self):
        graph = nx.MultiGraph()
        graph.add_nodes_from([
            (0, {"x": -2, "y": 0}), (1, {"x": 2, "y": 0}),
            (2, {"x": 8, "y": 0}), (3, {"x": 12, "y": 0}),
        ])
        graph.add_edge(2, 3, key="far")
        graph.add_edge(0, 1, key="first")
        graph.add_edge(0, 1, key="second")
        orders = set()
        for seed in range(6):
            order = local_order(graph, (0, 0), seed)
            tied = [edge for edge in random_order(graph, seed) if edge[2] != "far"]
            self.assertEqual(order, tied + [(2, 3, "far")])
            self.assertEqual(order, local_order(graph, (0, 0), seed))
            orders.add(tuple(order))
        self.assertEqual(len(orders), 2)

    def test_local_closures_are_nested_and_match_random_budget(self):
        graph = nx.path_graph(5)
        for node in graph:
            graph.nodes[node].update(x=node, y=0)
        for i, edge in enumerate(graph.edges):
            graph.edges[edge]["length"] = 2 ** i
        order = local_order(graph, (4, 0), seed=3)
        self.assertEqual(order, [(3, 4), (2, 3), (1, 2), (0, 1)])

        qs = [0, 0.1, 0.3, 0.4, 0.5, 0.75, 1]
        local = curve(graph, order, qs)
        random = curve(graph, random_order(graph, seed=3), qs)
        self.assertEqual([row["removed_edges"] for row in local], [0, 0, 1, 1, 2, 3, 4])
        self.assertEqual(
            [(row["removed_edges"], row["q"]) for row in local],
            [(row["removed_edges"], row["q"]) for row in random],
        )
        self.assertEqual(
            [row["removed_length_fraction"] for row in local],
            [length / 15 for length in [0, 0, 8, 8, 12, 14, 15]],
        )


class LocalGeometryTests(unittest.TestCase):
    def setUp(self):
        try:
            from shapely import geometry
        except ModuleNotFoundError as exc:
            if exc.name != "shapely":
                raise
            self.skipTest("Shapely is available with the optional geo dependencies")
        self.geometry = geometry

    def test_seeded_centers_stay_inside_concave_polygon_and_out_of_hole(self):
        polygon = self.geometry.Polygon(
            [(0, 0), (8, 0), (8, 4), (4, 4), (4, 8), (0, 8)],
            holes=[[(1, 1), (3, 1), (3, 3), (1, 3)]],
        )
        centers = [sample_local_center(polygon, seed) for seed in range(64)]
        self.assertEqual(centers, [sample_local_center(polygon, seed) for seed in range(64)])
        self.assertEqual(len(set(centers)), 64)
        for center in centers:
            self.assertTrue(polygon.contains(self.geometry.Point(center)))

    def test_multipolygon_sampling_respects_component_area(self):
        small = self.geometry.box(0, 0, 1, 1)
        large = self.geometry.box(2, 0, 5, 1)
        polygon = self.geometry.MultiPolygon([small, large])
        points = [self.geometry.Point(sample_local_center(polygon, seed)) for seed in range(400)]
        self.assertTrue(all(polygon.contains(point) for point in points))
        fraction_in_small = sum(small.contains(point) for point in points) / len(points)
        self.assertAlmostEqual(fraction_in_small, 0.25, delta=0.06)

    def test_center_sampling_rejects_unsuitable_geometries(self):
        for geometry in [
            self.geometry.Polygon(),
            self.geometry.Polygon([(0, 0), (2, 2), (0, 2), (2, 0)]),
            self.geometry.LineString([(0, 0), (1, 1)]),
        ]:
            with self.subTest(geometry=geometry.wkt), self.assertRaises(ValueError):
                sample_local_center(geometry, seed=0)

    def test_center_sampling_rejects_boundary_points(self):
        from unittest.mock import patch

        polygon = self.geometry.box(0, 0, 4, 4)
        with patch("road_percolation.simulation.Random") as rng:
            rng.return_value.uniform.side_effect = [0, 2, 2, 4, 2, 2]
            self.assertEqual(sample_local_center(polygon, seed=0), (2, 2))

    def test_local_order_uses_half_of_line_length_and_node_midpoint(self):
        graph = nx.MultiGraph()
        graph.add_nodes_from([
            (0, {"x": 0, "y": 0}), (1, {"x": 4, "y": 0}),
            (2, {"x": 7, "y": 0}), (3, {"x": 15, "y": 0}),
        ])
        graph.add_edge(0, 1, key="bend", geometry=self.geometry.LineString(
            [(0, 0), (0, 10), (4, 10), (4, 0)],
        ))
        graph.add_edge(0, 1, key="straight")
        graph.add_edge(2, 3, key="far")
        bend, straight, far = (0, 1, "bend"), (0, 1, "straight"), (2, 3, "far")

        self.assertEqual(local_order(graph, (2, 0), seed=0), [straight, far, bend])
        self.assertEqual(local_order(graph, (2, 10), seed=0), [bend, straight, far])


class SimulationTests(unittest.TestCase):
    def test_multigraph_parallel_edges_and_isolates(self):
        graph = nx.MultiGraph()
        graph.add_nodes_from([0, 1, 2, 3])
        graph.add_edge(0, 1, key="first", length=2.0)
        graph.add_edge(0, 1, key="second", length=3.0)
        graph.add_edge(1, 2, key="bridge", length=5.0)
        order = [(0, 1, "first"), (0, 1, "second"), (1, 2, "bridge")]
        result = curve(graph, order, [0, Fraction(1, 3), Fraction(2, 3), 1])
        self.assertEqual([r["s1"] for r in result], [0.75, 0.75, 0.5, 0.25])
        self.assertEqual(result[-1]["components"], 4)
        self.assertEqual(result[1]["removed_length_fraction"], 0.2)
        self.assertEqual(graph.number_of_edges(), 3)

    def test_bridge_splits_two_blocks(self):
        graph = nx.Graph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)])
        edges = list(graph.edges())
        order = [(2, 3)] + [e for e in edges if e != (2, 3)]
        result = curve(graph, order, [0, Fraction(1, 7)])
        self.assertEqual((result[1]["s1"], result[1]["s2"]), (0.5, 0.5))

    def test_peak_of_mean_is_not_mean_of_peaks(self):
        graph = nx.path_graph(7)
        fractions = [0, 0.17, 0.34, 0.5, 0.67, 0.84, 1]
        first = curve(graph, [(2, 3), (0, 1), (4, 5), (1, 2), (3, 4), (5, 6)], fractions)
        second = curve(graph, [(0, 1), (3, 4), (1, 2), (4, 5), (2, 3), (5, 6)], fractions)
        self.assertEqual([row["s2"] for row in first], [n / 7 for n in [0, 3, 2, 2, 2, 1, 1]])
        self.assertEqual([row["s2"] for row in second], [n / 7 for n in [0, 1, 3, 2, 2, 1, 1]])

        summary = mean_curve([first, second])
        self.assertEqual([row["q"] for row in summary], [k / 6 for k in range(7)])
        self.assertEqual([row["q_requested"] for row in summary], fractions)
        for row, numerator in zip(summary, [0, 4, 5, 4, 4, 2, 2]):
            self.assertAlmostEqual(row["mean_s2"], numerator / 14)
            self.assertEqual(row["repetitions"], 2)
        self.assertEqual(threshold_candidates(summary), [2 / 6])

    def test_plateau_is_reported(self):
        graph = nx.path_graph(5)
        fractions = [0, 0.3, 0.5, 0.75, 1]
        first = curve(graph, [(1, 2), (0, 1), (2, 3), (3, 4)], fractions)
        second = curve(graph, [(0, 1), (2, 3), (1, 2), (3, 4)], fractions)
        summary = mean_curve([first, second])

        for row, expected in zip(summary, [0, 0.3, 0.3, 0.2, 0.2]):
            self.assertAlmostEqual(row["mean_s2"], expected)
        self.assertEqual(threshold_candidates(summary), [0.25, 0.5])

    def test_local_order(self):
        graph = nx.path_graph(4)
        for node in graph:
            graph.nodes[node].update(x=float(node), y=0.0)
        self.assertEqual(local_order(graph, (0, 0), 1), [(0, 1), (1, 2), (2, 3)])

    def test_random_order_reproducibility_and_parallel_keys(self):
        graph = nx.MultiGraph()
        edges = [(0, 1, "first"), (0, 1, "second"), (1, 2, "bridge")]
        graph.add_edges_from(edges)

        order = random_order(graph, seed=2)

        self.assertEqual(order, random_order(graph, seed=2))
        self.assertCountEqual(order, edges)

    def test_random_curve_closes_exact_prefix_and_preserves_graph(self):
        graph = nx.MultiGraph(district="synthetic")
        graph.add_node(3, label="initial isolate")
        graph.add_edge(0, 1, key="first", length=2.0)
        graph.add_edge(0, 1, key="second", length=3.0)
        graph.add_edge(1, 2, key="bridge", length=5.0)
        original = deepcopy(graph)
        order = random_order(graph, seed=2)
        fractions = [0, 0.02, 0.34, 0.66, 0.68, 1]
        counts = [0, 0, 1, 1, 2, 3]
        remaining_edges = []
        saved_nodes = []
        connected_components = nx.connected_components

        def record_graph(current):
            remaining_edges.append(set(current.edges(keys=True)))
            saved_nodes.append(set(current))
            return connected_components(current)

        with patch.object(nx, "connected_components", side_effect=record_graph):
            rows = curve(graph, order, fractions)

        self.assertEqual(remaining_edges, [set(order[k:]) for k in counts])
        self.assertEqual(saved_nodes, [set(original)] * len(fractions))
        self.assertEqual([row["removed_edges"] for row in rows], counts)
        self.assertEqual([row["q_requested"] for row in rows], fractions)
        self.assertEqual([row["q"] for row in rows], [0, 0, 1 / 3, 1 / 3, 2 / 3, 1])
        self.assertEqual(rows[-1]["components"], 4)
        self.assertEqual((rows[-1]["s1"], rows[-1]["s2"]), (0.25, 0.25))
        self.assertTrue(nx.utils.graphs_equal(graph, original))

    def test_closure_budget_rounding_at_boundaries(self):
        graph = nx.path_graph(51)
        fractions = [nextafter(0.58, 0), 0.58, nextafter(0.58, 1)]

        rows = curve(graph, random_order(graph, seed=2), fractions)
        self.assertEqual([row["removed_edges"] for row in rows], [28, 29, 29])

        graph = nx.path_graph(3)
        rows = curve(graph, random_order(graph, seed=2), [nextafter(0.5, 0), 0.5])
        self.assertEqual([row["removed_edges"] for row in rows], [0, 1])

    def test_invalid_inputs_fail_before_experiment(self):
        graph = nx.path_graph(3)
        for fractions in [[0.5, 0.2], [-0.1], [float("nan")]]:
            with self.assertRaises(ValueError):
                curve(graph, list(graph.edges()), fractions)
        with self.assertRaises(ValueError):
            random_order(nx.DiGraph([(1, 2)]), 0)
        with self.assertRaises(ValueError):
            curve(graph, [(0, 1)], [0])

    def test_control_graph_metrics_and_achieved_budget(self):
        graph = nx.MultiGraph()
        graph.add_nodes_from(range(4))
        order = [(0, 1, "first"), (0, 1, "second"), (1, 2, "bridge")]
        graph.add_edges_from(order)

        fractions = [0, 0.4, 0.7, 1]
        rows = curve(graph, order, fractions)

        self.assertEqual([row["q_requested"] for row in rows], fractions)
        self.assertEqual([row["q"] for row in rows], [0, 1 / 3, 2 / 3, 1])
        self.assertEqual([row["removed_edges"] for row in rows], [0, 1, 2, 3])
        self.assertEqual([row["components"] for row in rows], [2, 2, 3, 4])
        self.assertEqual([row["s1"] for row in rows], [0.75, 0.75, 0.5, 0.25])
        self.assertEqual([row["s2"] for row in rows], [0.25, 0.25, 0.25, 0.25])


if __name__ == "__main__":
    unittest.main()
