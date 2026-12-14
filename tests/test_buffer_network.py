from importlib.util import find_spec
import unittest

import networkx as nx

from road_percolation.boundary import expanded_curve


@unittest.skipUnless(all(find_spec(n) for n in ("shapely", "pyproj")), "buffer requires the geo extra")
class BufferNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from road_percolation.buffer_network import build_buffer_network
        from shapely.geometry import box
        cls.build = staticmethod(build_buffer_network)
        cls.box = staticmethod(box)

    def graphs(self):
        main = nx.MultiGraph(crs="EPSG:32637")
        raw = nx.MultiDiGraph(crs="EPSG:32637")
        coordinates = {1: (1, 1), 2: (5, 1), 3: (9, 1), 4: (5, 11), 6: (2, 2)}
        for node, (x, y) in coordinates.items():
            raw.add_node(node, x=x, y=y)
        for u, v, length, osmid in ((1, 2, 4, 10), (2, 3, 4, 11), (1, 4, 11, 12), (4, 3, 11, 13)):
            raw.add_edge(u, v, length=length, osmid=osmid)
            raw.add_edge(v, u, length=length, osmid=osmid)
        main.add_nodes_from((n, dict(raw.nodes[n])) for n in (1, 3, 6))
        main.add_edge(1, 3, length=8, source_edges=[(1, 2, 0), (2, 3, 0), (2, 1, 0), (3, 2, 0)])
        return main, raw

    def test_source_mapping_closes_both_directions_and_preserves_internal_isolate(self):
        main, raw = self.graphs()
        expanded, _, mapping, audit = self.build(main, raw, self.box(0, 0, 10, 10), self.box(-3, -3, 13, 13), 2)
        self.assertEqual(len(mapping[(1, 3, 0)]), 2)
        self.assertEqual(audit["main_nodes"], 3)
        rows = expanded_curve(main, expanded, [(1, 3, 0)], [0, 1], mapping)
        self.assertEqual(rows[-1]["s1"], 2 / 3)
        self.assertEqual(rows[-1]["components"], 2)
        without_detour = expanded.copy()
        without_detour.remove_node(4)
        rows = expanded_curve(main, without_detour, [(1, 3, 0)], [0, 1], mapping)
        self.assertEqual(rows[-1]["components"], 3)
        self.assertEqual(raw.number_of_edges(), 8)

    def test_separate_main_direction_units_remain_separate(self):
        main = nx.MultiGraph(crs="EPSG:32637")
        raw = nx.MultiDiGraph(crs="EPSG:32637")
        raw.add_node(1, x=1, y=1)
        raw.add_node(2, x=5, y=1)
        raw.add_edge(1, 2, length=4, osmid=10)
        raw.add_edge(2, 1, length=4, osmid=10)
        main.add_nodes_from(raw.nodes(data=True))
        main.add_edge(1, 2, length=4, source_edges=[(1, 2, 0)])
        main.add_edge(1, 2, length=4, source_edges=[(2, 1, 0)])
        expanded, _, mapping, audit = self.build(main, raw, self.box(0, 0, 10, 10), self.box(-3, -3, 13, 13), 2)
        self.assertEqual(audit["opposite_pairs_kept_separate_to_match_main"], 1)
        rows = expanded_curve(main, expanded, list(main.edges(keys=True)), [0, 0.5, 1], mapping)
        self.assertEqual([r["s1"] for r in rows], [1, 1, 0.5])

    def test_rejects_incomplete_coverage_and_unmapped_reverse_alias(self):
        main, raw = self.graphs()
        with self.assertRaisesRegex(ValueError, "не покрывает"):
            self.build(main, raw, self.box(0, 0, 10, 10), self.box(0, 0, 10, 10), 2)
        main[1][3][0]["source_edges"].remove((2, 1, 0))
        with self.assertRaisesRegex(ValueError, "Встречная копия"):
            self.build(main, raw, self.box(0, 0, 10, 10), self.box(-3, -3, 13, 13), 2)

    def test_rejects_modified_segment_length(self):
        main, raw = self.graphs()
        main[1][3][0]["length"] = 9
        with self.assertRaisesRegex(ValueError, "длина"):
            self.build(main, raw, self.box(0, 0, 10, 10), self.box(-3, -3, 13, 13), 2)


if __name__ == "__main__":
    unittest.main()
