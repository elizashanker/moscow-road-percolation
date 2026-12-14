import unittest

import networkx as nx

from road_percolation.multimodal import compare_access, reachable_pairs


class MultimodalTests(unittest.TestCase):
    def test_partial_closure_can_be_bypassed_by_metro(self):
        walk = nx.Graph([(1, 2), (2, 3), (3, 4)])
        rail = nx.Graph([("a", "transfer"), ("transfer", "b")])
        points = {1, 2, 3, 4}
        result = compare_access(walk, rail, [(1, "a"), (4, "b")], points, [(2, 3)])
        self.assertEqual((result["walk_pairs"], result["metro_pairs"], result["restored_pairs"]), (2, 6, 4))
        self.assertEqual(walk.number_of_edges(), 3)

    def test_no_access_without_both_real_approaches(self):
        walk = nx.Graph([(1, 2), (3, 4)])
        rail = nx.Graph([("a", "b")])
        result = compare_access(walk, rail, [(1, "a")], {1, 2, 3, 4}, [])
        self.assertEqual(result["restored_pairs"], 0)

    def test_parallel_keys_and_fixed_isolate(self):
        walk = nx.MultiGraph()
        walk.add_edge(1, 2, key="closed")
        walk.add_edge(1, 2, key="open")
        walk.add_node(3)
        result = compare_access(walk, nx.Graph(), [], {1, 2, 3}, [(1, 2, "closed")])
        self.assertEqual(result["walk_access"], 1 / 3)
        self.assertEqual(result["metro_access"], 1 / 3)

    def test_rejects_unknown_points_or_approaches(self):
        graph = nx.path_graph(3)
        with self.assertRaises(ValueError):
            reachable_pairs(graph, {0, 3})
        with self.assertRaises(ValueError):
            compare_access(graph, nx.Graph(), [(0, "неизвестная станция")], {0, 1}, [])

    def test_route_requires_consecutive_confirmed_areas(self):
        from road_percolation.multimodal import transit_graph

        def member(node, role):
            return dict(type="node", ref=str(node), role=role)

        data = {
            "entrances": {"11": {}, "22": {}},
            "relations": {
                "a": dict(tags={"public_transport": "stop_area"},
                          members=[member(1, "stop"), member(11, "")]),
                "b": dict(tags={"public_transport": "stop_area"},
                          members=[member(2, "stop"), member(22, "")]),
                "c": dict(tags={"public_transport": "stop_area"}, members=[member(3, "stop")]),
                "route": dict(tags={"route": "subway"},
                              members=[member(i, "stop") for i in [1, 99, 2, 3]]),
            },
        }
        rail, entrances, _, _ = transit_graph(data, [])
        self.assertEqual(list(rail.edges()), [("b", "c")])
        self.assertEqual(entrances[11], {"a"})
        self.assertEqual(entrances[22], {"b"})
