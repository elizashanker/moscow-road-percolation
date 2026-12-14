from decimal import Decimal
from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

import networkx as nx

if find_spec("osmnx") is not None:
    import osmnx as ox
    from pyproj import Transformer
    from shapely import LineString, Polygon, transform

    from scripts import fetch_osm
    from road_percolation.road_graphs import (
        METRIC_CRS, graph_statistics, prepare_graphs, simplify_directed, to_undirected,
    )


@unittest.skipUnless(find_spec("osmnx") is not None, "требуются зависимости [geo]")
class RoadGraphTests(unittest.TestCase):
    def make_graph(self, points):
        graph = nx.MultiDiGraph(crs=METRIC_CRS)
        graph.add_nodes_from((node, {"x": x, "y": y}) for node, x, y in points)
        return graph

    def setUp(self):
        self.graph = self.make_graph([(1, 0, 0), (2, 4, 0)])
        self.line = LineString([(0, 0), (4, 0)])
        self.reverse = self.line.reverse()

    def add_edge(self, u, v, key, osm_id, geometry):
        self.graph.add_edge(u, v, key=key, osmid=osm_id, length=4, geometry=geometry, maxspeed="60")

    def test_pairs_reverse_geometry_and_keeps_source_edges(self):
        self.add_edge(1, 2, 3, [30, 25], self.line)
        self.add_edge(2, 1, 8, [25, 30], self.reverse)
        result, counts = to_undirected(self.graph)

        self.assertIs(type(result), nx.MultiGraph)
        self.assertEqual([counts[k] for k in ("merged_pairs", "unmatched_directed_edges", "ambiguous_matches")],
                         [1, 0, 0])
        self.assertEqual(list(result.edges(keys=True)), [(1, 2, 0)])
        edge = result.edges[1, 2, 0]
        self.assertEqual(edge["source_edges"], [(1, 2, 3), (2, 1, 8)])
        self.assertEqual(edge["maxspeed"], "60")
        self.assertEqual(self.graph.number_of_edges(), 2)

    def test_parallel_roads_keep_distinct_keys_after_pairing(self):
        curved = LineString([(0, 0), (2, 1), (4, 0)])
        self.add_edge(1, 2, 0, 10, self.line)
        self.add_edge(2, 1, 1, 10, self.reverse)
        self.add_edge(1, 2, 1, 20, curved)
        self.add_edge(2, 1, 0, 20, curved.reverse())
        result, counts = to_undirected(self.graph)
        self.assertEqual(result.number_of_edges(1, 2), 2)
        self.assertEqual({edge["osmid"] for edge in result[1][2].values()}, {10, 20})
        self.assertEqual(counts["merged_pairs"], 2)

    def test_same_geometry_different_ids_and_same_direction_stay_separate(self):
        self.add_edge(1, 2, 0, 10, self.line)
        self.add_edge(1, 2, 1, 10, self.line)
        self.add_edge(2, 1, 0, 20, self.reverse)
        result, counts = to_undirected(self.graph)
        self.assertEqual(result.number_of_edges(1, 2), 3)
        self.assertEqual(counts["unmatched_directed_edges"], 3)
        self.assertEqual(counts["ambiguous_matches"], 0)

    def test_ambiguous_group_is_logged_and_kept(self):
        self.add_edge(1, 2, 0, 10, self.line)
        self.add_edge(1, 2, 1, 10, self.line)
        self.add_edge(2, 1, 0, 10, self.reverse)
        result, counts = to_undirected(self.graph)
        self.assertEqual(result.number_of_edges(), 3)
        self.assertEqual(counts["merged_pairs"], 0)
        self.assertEqual(counts["unmatched_directed_edges"], 3)
        self.assertEqual(counts["ambiguous_matches"], 1)
        self.assertEqual(counts["ambiguous_edge_groups"], [
            {"reason": "multiple_matching_opposite_edges",
             "forward": [(1, 2, 0), (1, 2, 1)], "reverse": [(2, 1, 0)]},
        ])

    def test_explicit_geometry_must_be_reversed_to_pair(self):
        for geometry in (self.line, LineString([(4, 0), (2, 1), (0, 0)])):
            with self.subTest(geometry=geometry):
                self.graph.clear_edges()
                self.add_edge(1, 2, 0, 10, self.line)
                self.add_edge(2, 1, 0, 10, geometry)
                result, counts = to_undirected(self.graph)
                self.assertEqual(result.number_of_edges(), 2)
                self.assertEqual(counts["unmatched_directed_edges"], 2)

    def test_missing_primitive_geometry_pairs_without_mutating_input(self):
        self.graph.add_edge(1, 2, osmid=10, length=4)
        self.graph.add_edge(2, 1, osmid=10, length=4)
        result, counts = to_undirected(self.graph)
        self.assertEqual(counts["merged_pairs"], 1)
        self.assertEqual(result.number_of_edges(), 1)
        self.assertEqual(len(result.edges[1, 2, 0]["source_edges"]), 2)
        self.assertNotIn("geometry", self.graph.edges[1, 2, 0])

    def test_missing_chain_geometry_does_not_guess_straight_path(self):
        self.graph.add_edge(1, 2, osmid=10, source_edges=[(1, 3, 0), (3, 2, 0)])
        self.graph.add_edge(2, 1, osmid=10, source_edges=[(2, 3, 0), (3, 1, 0)])
        result, counts = to_undirected(self.graph)
        self.assertEqual(counts["merged_pairs"], 0)
        self.assertEqual(result.number_of_edges(), 2)

    def test_simplification_keeps_ring_parallel_roads_and_isolate(self):
        graph = self.make_graph([
            (1, 0, 0), (2, 2, 0), (3, 1, 1), (4, 4, 4), (5, 5, 5), (6, 6, 6),
            (7, 10, 10), (8, 11, 11), (9, 12, 12), (10, 4, 6),
        ])
        for u, v in [(1, 2), (2, 3), (3, 1), (4, 5), (4, 5), (5, 6), (7, 8), (8, 9)]:
            graph.add_edge(u, v, osmid=10, length=2)

        with patch.object(ox.simplification, "simplify_graph", wraps=ox.simplification.simplify_graph) as simplify:
            result = simplify_directed(graph, simplify)
        self.assertIs(simplify.call_args.kwargs["remove_rings"], False)
        self.assertEqual(graph_statistics(result)["component_sizes"], [3, 3, 2, 1])
        self.assertEqual(result.number_of_edges(4, 5), 2)
        self.assertNotIn(8, result)
        self.assertIn(8, graph)
        self.assertEqual(set(result[3]), {1})
        self.assertEqual(graph_statistics(result)["isolated_nodes"], 1)

    def test_boundary_variants_keep_vertices_and_delete_only_outside_edges(self):
        polygon = Polygon([(0, 0), (10, 0), (10, 10), (7, 10), (7, 3), (3, 3), (3, 10), (0, 10)])
        graph = self.make_graph([
            (1, 2, 5), (2, 8, 5), (3, 2, 1), (4, 8, 1),
            (5, 0, 0), (6, 10, 0), (7, 9, 9), (8, 1, 1),
        ])
        graph.add_edge(1, 2, osmid=10, geometry=LineString([(2, 5), (8, 5)]))
        graph.add_edge(1, 3, osmid=20)
        graph.add_edge(2, 4, osmid=30, geometry=LineString([(8, 5), (8, 1)]))
        graph.add_edge(5, 6, osmid=40, geometry=LineString([(0, 0), (10, 0)]))
        graph.add_edge(8, 8, osmid=50)

        all_edges, main, counts = prepare_graphs(graph, polygon, boundary_crs=METRIC_CRS)
        self.assertEqual(set(all_edges), set(graph))
        self.assertEqual(set(main), set(graph))
        self.assertEqual(graph_statistics(graph)["component_sizes"], [4, 2, 1, 1])
        self.assertEqual(graph_statistics(all_edges)["component_sizes"], [4, 2, 1, 1])
        self.assertEqual(graph_statistics(main)["component_sizes"], [2, 2, 2, 1, 1])
        self.assertEqual(graph_statistics(main)["isolated_nodes"], 2)
        self.assertEqual(counts["removed_self_loops"], 1)
        self.assertEqual(counts["boundary_edges"]["excluded_edges"], 1)
        self.assertAlmostEqual(counts["boundary_edges"]["outside_length_m"], 4)
        self.assertEqual(counts["boundary_edges"]["reconstructed_geometries"], 1)
        self.assertEqual(all_edges.edges[1, 3, 0]["geometry_source"], "endpoints")
        self.assertEqual(all_edges.edges[1, 3, 0]["geometry"], LineString([(2, 5), (2, 1)]))
        self.assertTrue(main.has_edge(5, 6))
        self.assertFalse(main.has_edge(1, 2))
        self.assertTrue(all_edges.has_edge(1, 2))
        self.assertTrue(graph.has_edge(8, 8))
        self.assertNotIn("geometry", graph.edges[1, 3, 0])

    def test_missing_geometry_can_be_excluded_or_fail_if_endpoints_are_inadequate(self):
        polygon = Polygon([(0, -1), (4, -1), (4, 1), (0, 1)], holes=[
            [(1, -0.5), (3, -0.5), (3, 0.5), (1, 0.5)],
        ])
        self.graph.add_edge(1, 2, osmid=20)
        _, main, counts = prepare_graphs(self.graph, polygon, boundary_crs=METRIC_CRS)
        self.assertEqual(main.number_of_edges(), 0)
        self.assertEqual(graph_statistics(main)["isolated_nodes"], 2)
        self.assertEqual(counts["boundary_edges"]["excluded_reconstructed_geometries"], 1)
        self.assertAlmostEqual(counts["boundary_edges"]["outside_length_m"], 2)

        self.graph.nodes[2]["x"] = self.graph.nodes[1]["x"]
        with self.assertRaisesRegex(ValueError, "нет корректной линии"):
            prepare_graphs(self.graph, polygon, boundary_crs=METRIC_CRS)

    def test_rejects_missing_and_duplicate_source_edges(self):
        self.add_edge(1, 2, 0, 10, self.line)
        polygon = Polygon([(0, -1), (4, -1), (4, 1), (0, 1)])
        for sources in ([], [(1, 2, 0), (1, 2, 0)]):
            with self.subTest(sources=sources):
                prepared = self.graph.copy()
                prepared.edges[1, 2, 0]["source_edges"] = sources
                with self.assertRaisesRegex(ValueError, "Нарушен учет исходных ребер"):
                    prepare_graphs(prepared, polygon, boundary_crs=METRIC_CRS, source_directed=self.graph)


@unittest.skipUnless(find_spec("osmnx") is not None, "требуются зависимости [geo]")
class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c, self.d = (37.55, 55.72), (37.56, 55.72), (37.56, 55.73), (37.55, 55.73)
        self.south = ((self.a[0] + self.b[0]) / 2, self.a[1])
        self.north = (self.south[0], self.c[1])
        self.polygon = Polygon([self.a, self.b, self.c, self.d])
        self.hole = [(37.553, 55.723), (37.557, 55.723), (37.557, 55.727), (37.553, 55.727)]
        self.with_hole = Polygon(self.polygon.exterior.coords, [self.hole])

    def graph_for(self, coords, *, with_geometry=True):
        graph = nx.MultiDiGraph(crs="EPSG:4326")
        graph.add_node(1, x=coords[0][0], y=coords[0][1])
        graph.add_node(2, x=coords[-1][0], y=coords[-1][1])
        graph.add_edge(1, 2, osmid=10)
        if with_geometry:
            graph.edges[1, 2, 0]["geometry"] = LineString(coords)
        return graph

    def assert_kept(self, coords, polygon, *, with_geometry=True):
        graph = self.graph_for(coords, with_geometry=with_geometry)
        all_edges, main, counts = prepare_graphs(graph, polygon)
        self.assertTrue(main.has_edge(1, 2, 0))
        self.assertEqual(all_edges.edges[1, 2, 0]["outside_length_m"], 0.0)
        self.assertEqual(counts["boundary_edges"]["outside_length_m"], 0.0)
        self.assertEqual(counts["boundary_edges"]["excluded_edges"], 0)
        return all_edges, counts

    def test_coincident_edges_with_different_boundary_and_road_vertices(self):
        north_boundary = Polygon([self.a, self.b, self.c, self.north, self.d])
        for label, polygon, coords in (
            ("same coordinates", self.polygon, [self.a, self.b]),
            ("extra boundary vertex", north_boundary, [self.d, self.c]),
            ("extra road vertex", self.polygon, [self.a, self.south, self.b]),
            ("reverse", self.polygon, [self.b, self.a]),
            ("reverse with extra road vertex", self.polygon, [self.b, self.south, self.a]),
            ("vertical with extra vertices", self.polygon, [self.b, (37.56, 55.723), (37.56, 55.727), self.c]),
        ):
            with self.subTest(label=label):
                self.assert_kept(coords, polygon)

    def test_regression_projected_chords_reported_628_meters(self):
        coords = [self.a, self.south, self.b]
        project = Transformer.from_crs(4326, 32637, always_xy=True).transform
        projected_road = transform(LineString(coords), project, interleaved=False)
        projected_polygon = transform(self.polygon, project, interleaved=False)
        old_outside_length = projected_road.difference(projected_polygon).length
        self.assertAlmostEqual(old_outside_length, 628.243, places=3)
        self.assert_kept(coords, self.polygon)

    def test_keeps_outer_border_hole_border_and_single_touch(self):
        for label, polygon, coords in (
            ("part of outer boundary", self.polygon, [(37.552, 55.72), (37.558, 55.72)]),
            ("hole wall", self.with_hole, [self.hole[3], (37.555, 55.727), self.hole[2]]),
            ("single touch", self.polygon, [(37.552, 55.722), self.south, (37.558, 55.722)]),
        ):
            with self.subTest(label=label):
                self.assert_kept(coords, polygon)

    def test_excludes_real_outer_and_hole_crossings(self):
        for label, polygon, coords, meters in (
            ("crosses hole", self.with_hole, [(37.552, 55.725), (37.558, 55.725)], 251.265),
            ("ends outside", self.polygon, [(37.555, 55.725), (37.555, 55.715)], 556.517),
            ("exits and returns", self.polygon, [(37.552, 55.722), (37.555, 55.718), (37.558, 55.722)], 483.466),
        ):
            with self.subTest(label=label):
                graph = self.graph_for(coords)
                all_edges, main, counts = prepare_graphs(graph, polygon)
                self.assertEqual(counts["boundary_edges"]["excluded_edges"], 1)
                self.assertAlmostEqual(counts["boundary_edges"]["outside_length_m"], meters, places=3)
                self.assertTrue(all_edges.has_edge(1, 2, 0))
                self.assertFalse(main.has_edge(1, 2, 0))
                self.assertEqual(set(main), set(graph))

    def test_reconstructs_in_shared_source_crs_and_records_it(self):
        polygon = Polygon([self.a, self.b, self.c, self.north, self.d])
        all_edges, counts = self.assert_kept([self.d, self.c], polygon, with_geometry=False)
        self.assertEqual(all_edges.edges[1, 2, 0]["geometry_source"], "endpoints")
        self.assertEqual(counts["boundary_edges"]["reconstructed_geometries"], 1)

    def test_rejects_unknown_or_mismatched_crs_before_reconstructing_line(self):
        for graph_crs, boundary_crs, error in (
            (None, "EPSG:4326", "Неизвестная CRS графа"),
            ("not-a-crs", "EPSG:4326", "Неизвестная CRS графа"),
            ("EPSG:4326", None, "Неизвестная CRS границы"),
            ("EPSG:4326", METRIC_CRS, "общая исходная CRS"),
        ):
            with self.subTest(graph_crs=graph_crs, boundary_crs=boundary_crs):
                graph = self.graph_for([self.a, self.b], with_geometry=False)
                graph.graph["crs"] = graph_crs
                with self.assertRaisesRegex(ValueError, error):
                    prepare_graphs(graph, self.polygon, boundary_crs=boundary_crs)

    def test_keeps_exact_diagonal_but_excludes_a_nearby_real_exit(self):
        diagonal = Polygon([self.a, self.c, self.b])
        coords = [self.a, (37.555, 55.725), self.c]
        self.assertFalse(diagonal.covers(LineString(coords)))
        _, counts = self.assert_kept(coords, diagonal)
        self.assertEqual(counts["boundary_edges"]["rule"]["grid_decimal_places"], 3)

        outside = [self.a, (37.555, 55.72500001), self.c]
        all_edges, main, counts = prepare_graphs(self.graph_for(outside), diagonal)
        self.assertEqual(counts["boundary_edges"]["rule"]["grid_decimal_places"], 8)
        self.assertGreater(counts["boundary_edges"]["outside_length_m"], 0)
        self.assertEqual(counts["boundary_edges"]["excluded_edges"], 1)
        self.assertTrue(all_edges.has_edge(1, 2))
        self.assertFalse(main.has_edge(1, 2))

    def test_stops_when_the_exact_decimal_grid_cannot_be_represented(self):
        coords = [self.a, (37.550000000000004, 55.725), self.d]
        with self.assertRaisesRegex(ValueError, "нельзя точно представить"):
            prepare_graphs(self.graph_for(coords), self.polygon)

    def assert_district_boundary_segments(self, slug, expected_count):
        path = fetch_osm.ROOT / "data/raw" / f"{slug}.geojson"
        if not path.is_file():
            self.skipTest(f"нет локального снимка {path.name}")
        polygon, _ = fetch_osm.read_boundary(path, fetch_osm.BOUNDARIES[slug])
        rings = json.loads(path.read_bytes(), parse_float=Decimal)["features"][0]["geometry"]["coordinates"]
        digits = max(-Decimal(value).normalize().as_tuple().exponent for ring in rings for xy in ring for value in xy)
        graph = nx.MultiDiGraph(crs="EPSG:4326")
        segments = 0
        for ring in rings:
            for start, end in zip(ring, ring[1:]):
                midpoint = [(x + y) / 2 for x, y in zip(start, end)]
                if start == end or any(value != value.quantize(Decimal(1).scaleb(-digits)) for value in midpoint):
                    continue
                segments += 1
                coords = [tuple(map(float, xy)) for xy in (start, midpoint, end)]
                for line in (coords, coords[::-1]):
                    u = len(graph) + 1
                    v = u + 1
                    graph.add_node(u, x=line[0][0], y=line[0][1])
                    graph.add_node(v, x=line[-1][0], y=line[-1][1])
                    graph.add_edge(u, v, osmid=u, geometry=LineString(line))
        self.assertEqual(segments, expected_count)

        all_edges, main, counts = prepare_graphs(graph, polygon)
        self.assertEqual(set(main), set(graph))
        self.assertEqual(set(main.edges(keys=True)), set(all_edges.edges(keys=True)))
        self.assertEqual(main.number_of_edges(), 2 * expected_count)
        self.assertEqual(counts["boundary_edges"]["excluded_edges"], 0)
        self.assertEqual(counts["boundary_edges"]["outside_length_m"], 0.0)
        self.assertEqual(counts["boundary_edges"]["rule"]["grid_decimal_places"], digits)
        project = Transformer.from_crs(4326, 32637, always_xy=True).transform
        for u, v, key, data in graph.edges(keys=True, data=True):
            self.assertEqual(main.edges[u, v, key]["outside_length_m"], 0.0)
            self.assertEqual(main.edges[u, v, key]["geometry"], transform(data["geometry"], project, interleaved=False))

    def test_khamovniki_all_43_coincident_segments_in_both_directions(self):
        self.assert_district_boundary_segments("khamovniki", 43)

    def test_basmanny_all_144_coincident_segments_in_both_directions(self):
        self.assert_district_boundary_segments("basmanny", 144)


if __name__ == "__main__":
    unittest.main()
