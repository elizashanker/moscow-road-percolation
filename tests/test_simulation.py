import unittest
import networkx as nx

from road_percolation.simulation import curve, local_order, mean_curve, random_order, threshold_candidates


class SimulationTests(unittest.TestCase):
    def test_multigraph_parallel_edges_and_isolates(self):
        graph = nx.MultiGraph()
        graph.add_nodes_from([0, 1, 2, 3])
        graph.add_edge(0, 1, key="first", length=2.0)
        graph.add_edge(0, 1, key="second", length=3.0)
        graph.add_edge(1, 2, key="bridge", length=5.0)
        order = [(0, 1, "first"), (0, 1, "second"), (1, 2, "bridge")]
        result = curve(graph, order, [0, 1 / 3, 2 / 3, 1])
        self.assertEqual([r["s1"] for r in result], [0.75, 0.75, 0.5, 0.25])
        self.assertEqual(result[-1]["components"], 4)
        self.assertEqual(result[1]["removed_length_fraction"], 0.2)
        self.assertEqual(graph.number_of_edges(), 3)

    def test_bridge_splits_two_blocks(self):
        graph = nx.Graph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)])
        edges = list(graph.edges())
        order = [(2, 3)] + [e for e in edges if e != (2, 3)]
        result = curve(graph, order, [0, 1 / 7])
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

    def test_local_and_random_reproducibility(self):
        graph = nx.path_graph(4)
        for node in graph:
            graph.nodes[node].update(x=float(node), y=0.0)
        self.assertEqual(local_order(graph, (0, 0), 1), [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(random_order(graph, 2), random_order(graph, 2))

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
