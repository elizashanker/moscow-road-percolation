import unittest
from unittest.mock import patch

import networkx as nx

from road_percolation.boundary import expanded_curve, internal_component_sizes


class BoundarySensitivityTests(unittest.TestCase):
    def test_external_path_and_external_only_component(self):
        main = nx.Graph([("a", "b")])
        main.add_node("isolate")
        expanded = main.copy()
        expanded.add_edges_from([("a", "x"), ("x", "b"), ("p", "q")])
        snapshot = expanded.copy()
        rows = expanded_curve(main, expanded, [("a", "b")], [0, 1],
                              {("a", "b"): [("a", "b")]})
        self.assertEqual(internal_component_sizes(expanded, main), [2, 1])
        for row in rows:
            self.assertEqual((row["s1"], row["s2"], row["components"]), (2 / 3, 1 / 3, 2))
        self.assertEqual(rows[-1]["removed_edges"], 1)
        self.assertTrue(nx.utils.graphs_equal(expanded, snapshot))

    def test_grouped_segments_and_parallel_keys(self):
        main = nx.MultiGraph()
        main.add_edge("a", "b", key="split")
        main.add_edge("a", "b", key="direct")
        expanded = nx.MultiGraph()
        expanded.add_edge("a", "x", key=0)
        expanded.add_edge("x", "b", key=0)
        expanded.add_edge("a", "b", key="direct")
        expanded.add_edge("x", "external", key=0)
        order = [("b", "a", "direct"), ("b", "a", "split")]
        mapping = {
            ("a", "b", "split"): [("x", "a", 0), ("b", "x", 0)],
            ("a", "b", "direct"): [("b", "a", "direct")],
        }
        remove_edge = nx.MultiGraph.remove_edge
        with patch.object(nx.MultiGraph, "remove_edge", autospec=True, side_effect=remove_edge) as remove:
            rows = expanded_curve(main, expanded, order, [0, 0.5, 1], mapping)
        self.assertEqual(
            [(frozenset(call.args[1:3]), call.args[3]) for call in remove.call_args_list],
            [(frozenset(("a", "b")), "direct"), (frozenset(("a", "x")), 0),
             (frozenset(("b", "x")), 0)],
        )
        self.assertEqual([row["removed_edges"] for row in rows], [0, 1, 2])
        self.assertEqual([row["components"] for row in rows], [1, 1, 2])
        self.assertEqual([row["s1"] for row in rows], [1, 1, 0.5])
        self.assertEqual([row["s2"] for row in rows], [0, 0, 0.5])
        self.assertEqual(expanded.number_of_edges(), 4)

    def test_rejects_missing_internal_vertices_and_shared_segments(self):
        with self.assertRaises(ValueError):
            internal_component_sizes(nx.Graph([(0, 1)]), {0, 2})
        main = nx.MultiGraph()
        main.add_edge(0, 1, key=0)
        main.add_edge(0, 1, key=1)
        order = list(main.edges(keys=True))
        with self.assertRaisesRegex(ValueError, "неоднозначное"):
            expanded_curve(main, main, order, [0, 1], {edge: [(0, 1, 0)] for edge in order})
