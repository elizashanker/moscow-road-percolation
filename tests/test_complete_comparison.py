from importlib.util import find_spec
import unittest

import networkx as nx

from road_percolation.comparison import bootstrap_trajectories, length_curve, redundancy_metrics


class ComparisonMetricsTests(unittest.TestCase):
    def test_bridges_parallel_paths_and_initial_isolate(self):
        graph = nx.MultiGraph()
        graph.add_edges_from([(1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (4, 5)])
        graph.add_node(6)
        stats = redundancy_metrics(graph)
        self.assertEqual(stats["bridges"], 1)
        self.assertAlmostEqual(stats["bridge_fraction"], 1 / 6)
        self.assertEqual(stats["largest_bridge_free_block"], 3)
        self.assertAlmostEqual(stats["two_edge_disjoint_pair_fraction"], 8 / 30)
        self.assertAlmostEqual(stats["initial_s1"], 5 / 6)
        self.assertEqual(graph.number_of_edges(), 6)

    def test_length_budget_visits_states_between_saved_grid_points(self):
        graph = nx.MultiGraph()
        for i, length in enumerate([1, 9, 1, 9]):
            graph.add_edge(i, i + 1, length=length)
        rows = list(length_curve(graph, list(graph.edges(keys=True)), [0, 0.25, 0.5, 1]))
        self.assertEqual([r["removed_edges"] for r in rows], [0, 1, 2, 4])
        self.assertAlmostEqual(rows[1]["s1"], 4 / 5)
        self.assertAlmostEqual(rows[1]["achieved_length_fraction"], 1 / 20)
        self.assertAlmostEqual(rows[1]["length_fraction_gap"], 0.2)
        self.assertEqual(rows[-1]["components"], 5)

    def test_length_budget_keeps_order_and_zero_length_ties(self):
        graph = nx.MultiGraph()
        for i, length in enumerate([0, 2, 0, 8]):
            graph.add_edge(i, i + 1, length=length)
        rows = list(length_curve(graph, list(graph.edges(keys=True)), [0, 0.1, 0.2, 1]))
        self.assertEqual([r["removed_edges"] for r in rows], [1, 1, 3, 4])
        for row in rows:
            self.assertLessEqual(row["achieved_length_fraction"], row["budget"])

    def test_invalid_lengths_budgets_and_order_are_rejected(self):
        graph = nx.MultiGraph()
        graph.add_edge(1, 2, length=1)
        order = list(graph.edges(keys=True))
        for budgets in ([0.5, 0.1], [0.1, 0.1], [float("nan")], [1.1]):
            with self.subTest(budgets=budgets), self.assertRaises(ValueError):
                list(length_curve(graph, order, budgets))
        with self.assertRaises(ValueError):
            list(length_curve(graph, [], [0, 1]))
        graph[1][2][0]["length"] = -1
        with self.assertRaises(ValueError):
            list(length_curve(graph, order, [0, 1]))

    @unittest.skipUnless(find_spec("numpy"), "bootstrap requires numpy")
    def test_bootstrap_preserves_dependence_across_budget_points(self):
        import numpy as np
        values = [[0.1, 0.2, 0.5], [0.3, 0.6, 0.5], [0.4, 0.8, 0.5]]
        boot = bootstrap_trajectories(values, 300, np.random.default_rng(42))
        np.testing.assert_allclose(boot[:, 1], 2 * boot[:, 0])
        np.testing.assert_array_equal(boot[:, 2], np.full(300, 0.5))
        self.assertGreater(float(np.std(boot[:, 0])), 0)


if __name__ == "__main__":
    unittest.main()
