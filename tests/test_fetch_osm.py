from collections import Counter
from decimal import Decimal
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import networkx as nx

if find_spec("osmnx") is not None:
    from shapely import LineString

    from scripts import fetch_osm


@unittest.skipUnless(find_spec("osmnx") is not None, "требуются зависимости [geo]")
class FetchTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp)
        (self.root / "data/raw").mkdir(parents=True)
        (self.root / "data/processed").mkdir()
        self.districts = [
            {"slug": "khamovniki", "name": "Хамовники"},
            {"slug": "basmanny", "name": "Басманный"},
        ]
        self.approved_boundaries = fetch_osm.BOUNDARIES.copy()
        self.boundaries = {}
        for district in self.districts:
            slug = district["slug"]
            osm_id, name, _ = fetch_osm.BOUNDARIES[slug]
            self.boundaries[slug] = (osm_id, name, self.write_boundary(slug, osm_id, name))
        self.enterContext(patch.object(fetch_osm, "BOUNDARIES", self.boundaries))

        for attr in ("connect", "connect_ex"):
            self.enterContext(patch.object(socket.socket, attr, side_effect=AssertionError("unexpected network")))
        self.enterContext(patch.object(socket, "getaddrinfo", side_effect=AssertionError("unexpected DNS")))
        self.geocoder = self.enterContext(patch.object(
            fetch_osm.ox, "geocode_to_gdf", side_effect=AssertionError("unexpected geocoder"),
        ))
        self.transport = self.enterContext(patch.object(
            fetch_osm._overpass, "_overpass_request", side_effect=AssertionError("unexpected download"),
        ))

    def write_boundary(self, slug, osm_id, name, *, osm_type="relation", geometry=None, crs=None):
        if geometry is None:
            geometry = {"type": "Polygon", "coordinates": [[
                [37.55, 55.72], [37.56, 55.72], [37.56, 55.73], [37.55, 55.73], [37.55, 55.72],
            ]]}
        feature = {
            "type": "Feature",
            "properties": {
                "osm_type": osm_type,
                "osm_id": osm_id,
                "name": name,
                "retrieved_at_utc": "2026-11-28T20:17:45+00:00",
                "query_url": "https://example.invalid/search?q=test",
            },
            "geometry": geometry,
        }
        document = {"type": "FeatureCollection", "features": [feature]}
        if crs is not None:
            document["crs"] = {"type": "name", "properties": {"name": crs}}
        path = self.root / "data/raw" / f"{slug}.geojson"
        payload = json.dumps(document).encode("utf-8")
        path.write_bytes(payload)
        return sha256(payload).hexdigest()

    def use_fake_osm(self):
        self.transport.side_effect = None
        self.transport.return_value = {
            "osm3s": {"timestamp_osm_base": "2026-11-28T21:00:00Z"},
            "elements": [
                {"type": "node", "id": 1, "lon": 37.552, "lat": 55.722},
                {"type": "node", "id": 2, "lon": 37.553, "lat": 55.723},
                {"type": "node", "id": 3, "lon": 37.554, "lat": 55.724},
                {"type": "way", "id": 12, "nodes": [1, 2, 3], "tags": {"highway": "residential"}},
            ],
        }

    def outputs(self):
        return [
            path for district in self.districts
            for path in fetch_osm.output_paths(self.root, district["slug"]).values()
        ]

    def assert_clean_output(self):
        self.assertTrue(all(not path.exists() for path in self.outputs()))
        self.assertEqual(list((self.root / "data").glob(".road-graphs-*")), [])

    def test_checks_all_inputs_before_download(self):
        path = self.root / "data/raw/basmanny.geojson"
        with path.open("ab") as file:
            file.write(b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fetch_osm.build_snapshots(self.root, self.districts)
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "basmanny.geojson"):
            fetch_osm.build_snapshots(self.root, self.districts)
        self.transport.assert_not_called()
        self.geocoder.assert_not_called()
        self.assert_clean_output()

    def test_requires_both_district_fields_before_download(self):
        for districts, field in (
            (None, "districts"),
            ([self.districts[0], {"name": "Басманный"}], r"district\.slug"),
            ([self.districts[0], {"slug": "basmanny"}], r"district\.name"),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    fetch_osm.build_snapshots(self.root, districts)
                self.transport.assert_not_called()
                self.assert_clean_output()

    def test_requires_boundary_identity_and_checksum_before_download(self):
        osm_id, name, digest = self.boundaries["basmanny"]
        for boundary in ((None, name, digest), (osm_id, None, digest), (osm_id, name, None)):
            with self.subTest(boundary=boundary):
                with patch.dict(self.boundaries, {"basmanny": boundary}):
                    with self.assertRaisesRegex(ValueError, "OSM ID, название и SHA-256"):
                        fetch_osm.build_snapshots(self.root, self.districts)
                self.transport.assert_not_called()
                self.assert_clean_output()

    def test_requires_download_parameters_before_download(self):
        for option in fetch_osm.DOWNLOAD_OPTIONS:
            with self.subTest(option=option):
                options = dict(fetch_osm.DOWNLOAD_OPTIONS)
                options.pop(option)
                with patch.object(fetch_osm, "DOWNLOAD_OPTIONS", options):
                    with self.assertRaisesRegex(ValueError, option):
                        fetch_osm.build_snapshots(self.root, self.districts)
                self.transport.assert_not_called()
                self.assert_clean_output()

    def test_requires_both_crs_parameters_before_download(self):
        for owner, attr in (
            (fetch_osm, "SOURCE_CRS"), (fetch_osm, "METRIC_CRS"), (fetch_osm.ox.settings, "default_crs"),
        ):
            with self.subTest(attr=attr):
                with patch.object(owner, attr, None):
                    with self.assertRaisesRegex(ValueError, "CRS"):
                        fetch_osm.build_snapshots(self.root, self.districts)
                self.transport.assert_not_called()
                self.assert_clean_output()

    def test_requires_all_output_paths_before_download(self):
        output_paths = fetch_osm.output_paths
        for missing_kind in output_paths(self.root, "basmanny"):
            with self.subTest(kind=missing_kind):
                def without_path(root, slug):
                    paths = output_paths(root, slug)
                    if slug == "basmanny":
                        paths.pop(missing_kind)
                    return paths

                with patch.object(fetch_osm, "output_paths", side_effect=without_path):
                    with self.assertRaisesRegex(ValueError, f"выходной путь {missing_kind}"):
                        fetch_osm.build_snapshots(self.root, self.districts)
                self.transport.assert_not_called()
                self.assert_clean_output()

    def test_rejects_wrong_boundary_properties_crs_and_geometry(self):
        slug = "khamovniki"
        path = self.root / "data/raw" / f"{slug}.geojson"
        osm_id, name, _ = self.boundaries[slug]
        cases = [
            ({"osm_id": 2}, "osm_id"),
            ({"name": "другой район"}, "name"),
            ({"osm_type": "way"}, "osm_type"),
            ({"crs": "EPSG:3857"}, "CRS"),
            ({"geometry": {"type": "Point", "coordinates": [37.55, 55.72]}}, "валидный"),
            ({"geometry": {"type": "Polygon", "coordinates": [[
                [0, 0], [1, 1], [0, 1], [1, 0], [0, 0],
            ]]}}, "валидный"),
        ]
        for overrides, error in cases:
            with self.subTest(overrides=overrides):
                digest = self.write_boundary(slug, **({"osm_id": osm_id, "name": name} | overrides))
                with self.assertRaisesRegex(ValueError, error):
                    fetch_osm.read_boundary(path, (osm_id, name, digest))

    def test_rejects_loss_of_significant_geojson_coordinate_digits(self):
        slug = "khamovniki"
        path = self.root / "data/raw" / f"{slug}.geojson"
        osm_id, name, _ = self.boundaries[slug]
        payload = path.read_bytes().replace(b"37.55,", b"37.5500000000000001,", 1)
        path.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, "теряются десятичные разряды"):
            fetch_osm.read_boundary(path, (osm_id, name, sha256(payload).hexdigest()))

    def test_every_output_path_is_protected_before_download(self):
        for path in self.outputs():
            with self.subTest(path=path):
                path.write_bytes(b"existing")
                try:
                    with self.assertRaisesRegex(FileExistsError, path.name):
                        fetch_osm.build_snapshots(self.root, self.districts)
                    self.assertEqual(path.read_bytes(), b"existing")
                finally:
                    path.unlink()
        self.transport.assert_not_called()
        self.assert_clean_output()

    def test_real_osmnx_pipeline_with_fake_response_round_trips_and_hashes(self):
        self.use_fake_osm()
        with patch.object(fetch_osm.ox, "graph_from_polygon", wraps=fetch_osm.ox.graph_from_polygon) as download:
            results = fetch_osm.build_snapshots(self.root, self.districts)
        self.assertEqual(len(results), 2)
        self.assertEqual(self.transport.call_count, 2)
        self.geocoder.assert_not_called()
        for call in download.call_args_list:
            self.assertEqual(call.kwargs, {
                "network_type": "drive", "simplify": False, "retain_all": True, "truncate_by_edge": False,
            })
        for district in self.districts:
            slug = district["slug"]
            paths = fetch_osm.output_paths(self.root, slug)
            metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            self.assertEqual(metadata["boundary"]["sha256"], self.boundaries[slug][2])
            self.assertEqual(metadata["boundary"]["retrieved_at_utc"], "2026-11-28T20:17:45+00:00")
            self.assertEqual(set(metadata["versions"]), {"python", "osmnx", "networkx", "geopandas", "shapely", "pyproj"})
            self.assertEqual(metadata["download"]["requests"][0], {
                "query": self.transport.call_args.args[0]["data"],
                "osm_base_timestamp_utc": "2026-11-28T21:00:00Z",
            })
            self.assertTrue(metadata["download"]["retrieved_at_utc"].endswith("+00:00"))
            self.assertEqual(metadata["download"]["before_simplification"]["nodes"], 3)
            self.assertEqual(metadata["preparation"]["merged_pairs"], 1)
            self.assertEqual(metadata["preparation"]["after_simplification"]["nodes"], 2)
            self.assertEqual(metadata["preparation"]["boundary_edges"]["rule"], {
                "exclusion": "exclude_edges_with_positive_outside_length",
                "classification": "covers and difference on the decimal grid of the common source CRS",
                "source_crs": "EPSG:4326",
                "grid_decimal_places": 3,
                "measurement_crs": "EPSG:32637",
                "status": "provisional_pending_team_confirmation",
            })
            for kind, graph_type, edge_count in (
                ("directed", nx.MultiDiGraph, 4), ("all_edges", nx.MultiGraph, 1), ("main", nx.MultiGraph, 1),
            ):
                graph = fetch_osm.load_road_graphml(paths[kind])
                self.assertIs(type(graph), graph_type)
                expected_nodes = {1, 2, 3} if kind == "directed" else {1, 3}
                self.assertEqual(set(graph), expected_nodes)
                self.assertEqual(graph.number_of_edges(), edge_count)
                self.assertEqual(metadata["graphs"][kind]["component_count"], 1)
                self.assertEqual(metadata["graphs"][kind]["component_sizes"], [len(expected_nodes)])
                self.assertEqual(metadata["graphs"][kind]["sha256"], sha256(paths[kind].read_bytes()).hexdigest())
                edge = next(iter(graph.edges(data=True)))[2]
                if kind == "directed":
                    self.assertNotIn("source_edges", edge)
                    self.assertNotIn("geometry", edge)
                else:
                    self.assertEqual(edge["geometry"].geom_type, "LineString")
                    self.assertEqual(edge["source_edges"], [(1, 2, 0), (2, 3, 0), (3, 2, 0), (2, 1, 0)])
                    self.assertEqual(graph.graph["crs"], "EPSG:32637")
        self.assertEqual(list((self.root / "data").glob(".road-graphs-*")), [])

    def use_oneway_roads(self, coords, roads):
        self.use_fake_osm()
        self.transport.return_value["elements"] = [
            {"type": "node", "id": node, "lon": x, "lat": y}
            for node, (x, y) in enumerate(coords, 1)
        ] + [
            {"type": "way", "id": way, "nodes": nodes, "tags": {"highway": "residential", "oneway": "yes"}}
            for way, nodes in enumerate(roads, 101)
        ]

    def read_checked_snapshots(self, slug):
        paths = fetch_osm.output_paths(self.root, slug)
        metadata = json.loads(paths["metadata"].read_bytes())
        graphs = {}
        for kind in ("directed", "all_edges", "main"):
            graph = fetch_osm.load_road_graphml(paths[kind])
            graphs[kind] = graph
            stats = metadata["graphs"][kind]
            self.assertEqual(stats["sha256"], sha256(paths[kind].read_bytes()).hexdigest())
            self.assertEqual(stats["path"], paths[kind].relative_to(self.root).as_posix())
            self.assertEqual(
                {key: stats[key] for key in fetch_osm.graph_statistics(graph)}, fetch_osm.graph_statistics(graph),
            )
        self.assertEqual(metadata["boundary"]["sha256"], self.boundaries[slug][2])
        self.transport.assert_called_once()
        self.geocoder.assert_not_called()
        return graphs, metadata

    def assert_diagonal_boundary_snapshot(self, slug, coordinates):
        source = fetch_osm.ROOT / "data/raw" / f"{slug}.geojson"
        if not source.is_file():
            self.skipTest(f"нет локального снимка {source.name}")
        approved = self.approved_boundaries[slug]
        payload = source.read_bytes()
        self.assertEqual(sha256(payload).hexdigest(), approved[2])
        self.boundaries[slug] = approved
        (self.root / "data/raw" / source.name).write_bytes(payload)
        exact = [tuple(map(Decimal, row)) for row in coordinates]
        rings = json.loads(payload, parse_float=Decimal)["features"][0]["geometry"]["coordinates"]
        segments = {
            frozenset((tuple(start), tuple(end)))
            for ring in rings for start, end in zip(ring, ring[1:])
        }
        start, middle, end = exact
        self.assertIn(frozenset((start, end)), segments)
        self.assertEqual(middle, tuple((a + b) / 2 for a, b in zip(start, end)))
        self.use_oneway_roads([tuple(map(float, row)) for row in exact], [[1, 2, 3]])
        district = next(row for row in self.districts if row["slug"] == slug)

        fetch_osm.build_snapshots(self.root, [district])
        graphs, metadata = self.read_checked_snapshots(slug)
        for kind, graph in graphs.items():
            self.assertIs(type(graph), nx.MultiDiGraph if kind == "directed" else nx.MultiGraph)
            self.assertEqual(set(graph), {1, 2, 3})
            self.assertEqual(set(graph.edges(keys=True)), {(1, 2, 0), (2, 3, 0)})
            self.assertEqual(list(nx.isolates(graph)), [])
            self.assertEqual(metadata["graphs"][kind]["component_sizes"], [3])
        preparation = metadata["preparation"]
        node_clip = preparation["node_clipping"]
        self.assertEqual(node_clip["raw_boundary_node_count"], 3)
        self.assertEqual(node_clip["raw_outside_node_count"], 0)
        self.assertEqual(node_clip["removed_node_count"], 0)
        self.assertEqual(node_clip["removed_edge_count"], 0)
        self.assertEqual(node_clip["removed_nodes"], [])
        self.assertEqual(node_clip["removed_edges"], [])
        self.assertEqual(node_clip["before"], node_clip["after"])
        self.assertEqual(preparation["boundary_edges"]["excluded_edges"], 0)
        self.assertEqual(preparation["boundary_edges"]["outside_length_m"], 0)
        self.assertEqual(metadata["download"]["acquisition_area"]["scope"], "expanded_rectangle")
        self.assertEqual(metadata["download"]["acquisition_area"]["margin_m"], 500)
        for u, v, key, data in graphs["all_edges"].edges(keys=True, data=True):
            self.assertEqual(data["source_edges"], [(u, v, key)])

    def test_khamovniki_diagonal_road_survives_the_full_pipeline(self):
        self.assert_diagonal_boundary_snapshot("khamovniki", [
            ("37.5418635", "55.7240396"), ("37.5415225", "55.7230477"), ("37.5411815", "55.7220558"),
        ])

    def test_basmanny_diagonal_road_survives_the_full_pipeline(self):
        self.assert_diagonal_boundary_snapshot("basmanny", [
            ("37.6479109", "55.7686079"), ("37.6468924", "55.7685523"), ("37.6458739", "55.7684967"),
        ])

    def test_exact_node_clip_and_edge_filter_record_different_exclusions(self):
        slug = "khamovniki"
        osm_id, name, _ = self.boundaries[slug]
        polygon = {"type": "Polygon", "coordinates": [
            [[37.55, 55.72], [37.56, 55.72], [37.56, 55.73], [37.55, 55.73], [37.55, 55.72]],
            [[37.553, 55.723], [37.557, 55.723], [37.557, 55.727], [37.553, 55.727], [37.553, 55.723]],
        ]}
        self.boundaries[slug] = (osm_id, name, self.write_boundary(slug, osm_id, name, geometry=polygon))
        self.use_oneway_roads([
            (37.552, 55.725), (37.555, 55.725), (37.558, 55.725),
            (37.559, 55.721), (37.561, 55.721),
        ], [[1, 2, 3], [4, 5]])

        fetch_osm.build_snapshots(self.root, self.districts[:1])
        graphs, metadata = self.read_checked_snapshots(slug)
        directed, all_edges, main = (graphs[kind] for kind in ("directed", "all_edges", "main"))
        self.assertEqual(set(directed), {1, 2, 3, 4, 5})
        self.assertEqual(set(directed.edges(keys=True)), {(1, 2, 0), (2, 3, 0), (4, 5, 0)})
        self.assertEqual(set(all_edges), {1, 3, 4})
        self.assertEqual(set(all_edges.edges(keys=True)), {(1, 3, 0)})
        self.assertEqual(list(nx.isolates(all_edges)), [4])
        self.assertEqual(set(main), set(all_edges))
        self.assertEqual(main.number_of_edges(), 0)
        preparation = metadata["preparation"]
        node_clip = preparation["node_clipping"]
        self.assertEqual(node_clip["raw_outside_node_count"], 2)
        self.assertEqual(node_clip["removed_node_count"], 1)
        self.assertEqual(node_clip["removed_nodes"], [5])
        self.assertEqual(node_clip["removed_node_reason"], "outside_district")
        self.assertEqual(node_clip["removed_edges"], [{
            "edge": [4, 5, 0], "source_edges": [[4, 5, 0]], "outside_endpoints": [5],
            "reason": "endpoint_outside_district",
        }])
        self.assertEqual(node_clip["removed_source_edge_count"], 1)
        self.assertEqual(node_clip["removed_edge_count"], 1)
        edge = all_edges.edges[1, 3, 0]
        self.assertEqual(edge["source_edges"], [(1, 2, 0), (2, 3, 0)])
        self.assertEqual(len(edge["geometry"].coords), 3)
        diagnostics = preparation["boundary_edges"]
        self.assertEqual(diagnostics["excluded_edges"], 1)
        self.assertEqual(diagnostics["edges"][0]["edge"], [1, 3, 0])
        self.assertEqual(diagnostics["edges"][0]["reason"], "positive_outside_length")
        self.assertAlmostEqual(diagnostics["outside_length_m"], 251.265, places=3)
        sources = Counter(edge["source_edges"])
        sources.update(tuple(source) for row in node_clip["removed_edges"] for source in row["source_edges"])
        self.assertEqual(sources, Counter(iter(directed.edges(keys=True))))

    def test_graphml_round_trip_preserves_attributes_and_literal_osm_tags(self):
        graph = nx.MultiDiGraph(crs="EPSG:32637", simplified=True, title="None", version=1)
        graph.add_node(1, x=12.3, y=45.6, street_count=2, ref="[42]", label="False")
        graph.add_node(2, x=13.4, y=45.7, ref="", label="road-percolation:v1:literal")
        geometry = LineString([(12.3, 45.6), (12.345678901234567, 45.66666666666667), (13.4, 45.7)])
        shared = {
            "osmid": [40, 42], "length": 320.5, "outside_length_m": 251.265, "geometry": geometry,
            "geometry_source": "original", "oneway": False, "reversed": True, "maxspeed": ["30", "50"],
            "lanes": "2", "highway": "residential", "bridge": "yes", "access": "yes",
        }
        graph.add_edge(1, 2, key=4, **shared, ref="[42]", name="True", source_edges=[(1, 2, 4)])
        graph.add_edge(1, 2, key=8, **shared, ref="123", name="None", source_edges=[(1, 2, 8)])
        graph.add_edge(2, 1, key=4, osmid=43, length=320.5, ref=["[42]", "123"],
                       name=["True", "None"], source_edges=[(2, 1, 4)])
        path = self.root / "typed.graphml"

        fetch_osm.stage_graph(graph, path)
        loaded = fetch_osm.load_road_graphml(path)
        self.assertIs(type(loaded), nx.MultiDiGraph)
        self.assertEqual(loaded.graph, graph.graph)
        for name in graph.graph:
            self.assertIs(type(loaded.graph[name]), type(graph.graph[name]))
        self.assertEqual(dict(loaded.nodes(data=True)), dict(graph.nodes(data=True)))
        for node, data in graph.nodes(data=True):
            for name, value in data.items():
                self.assertIs(type(loaded.nodes[node][name]), type(value))
        self.assertEqual(set(loaded.edges(keys=True)), set(graph.edges(keys=True)))
        for u, v, key, data in graph.edges(keys=True, data=True):
            actual = loaded.edges[u, v, key]
            self.assertEqual(actual, data)
            for name, value in data.items():
                self.assertIs(type(actual[name]), type(value))
            self.assertIs(type(actual["source_edges"][0]), tuple)
            if "geometry" in data:
                self.assertEqual(actual["geometry"].wkb, geometry.wkb)

    def ring_response(self, *, oneway=False, attachments=()):
        self.use_fake_osm()
        nodes = {
            1: (37.552, 55.722), 2: (37.554, 55.722), 3: (37.553, 55.723),
            4: (37.551, 55.721), 5: (37.555, 55.721),
        }
        ways = [{"type": "way", "id": 101, "nodes": [1, 2, 3, 1],
                 "tags": {"highway": "residential", "oneway": "yes" if oneway else "no"}}]
        for node, neighbor in attachments:
            ways.append({"type": "way", "id": 110 + node, "nodes": [node, neighbor],
                         "tags": {"highway": "residential"}})
        used_nodes = {node for way in ways for node in way["nodes"]}
        self.transport.return_value["elements"] = [
            {"type": "node", "id": node, "lon": nodes[node][0], "lat": nodes[node][1]}
            for node in sorted(used_nodes)
        ] + ways

    def read_ring_snapshot(self):
        path, = fetch_osm.build_snapshots(self.root, self.districts[:1])
        metadata = json.loads(path.read_text(encoding="utf-8"))
        paths = fetch_osm.output_paths(self.root, self.districts[0]["slug"])
        graphs = [fetch_osm.load_road_graphml(paths[kind]) for kind in ("directed", "all_edges", "main")]
        directed, all_edges, main = graphs
        preparation = metadata["preparation"]
        self.assertEqual(preparation["boundary_edges"]["excluded_edges"], 0)
        for graph in graphs:
            for _, data in graph.nodes(data=True):
                self.assertNotIn("_keep_road_vertex", data)
            for _, _, data in graph.edges(data=True):
                self.assertNotIn("merged_edges", data)
        self.assertEqual(Counter(iter(all_edges.edges(keys=True))), Counter(iter(main.edges(keys=True))))
        for graph in (all_edges, main):
            sources = Counter(source for _, _, data in graph.edges(data=True) for source in data["source_edges"])
            sources.update(tuple(row["edge"]) for row in preparation["removed_self_loop_edges"])
            self.assertEqual(sources, Counter(iter(directed.edges(keys=True))))
        return directed, all_edges, main, preparation

    def assert_triangle(self, graph, multiplicity):
        self.assertTrue({1, 2, 3} <= set(graph))
        self.assertTrue(nx.is_connected(graph.subgraph([1, 2, 3])))
        for u, v in ((1, 2), (2, 3), (3, 1)):
            self.assertEqual(graph.number_of_edges(u, v), multiplicity)

    def test_isolated_oneway_triangle_round_trip(self):
        self.ring_response(oneway=True)
        directed, all_edges, main, preparation = self.read_ring_snapshot()
        self.assertEqual(list(directed.edges()), [(1, 2), (2, 3), (3, 1)])
        self.assert_triangle(all_edges, 1)
        self.assert_triangle(main, 1)
        self.assertEqual(preparation["removed_self_loops"], 0)

    def test_isolated_two_way_triangle_round_trip(self):
        self.ring_response()
        directed, all_edges, main, preparation = self.read_ring_snapshot()
        self.assertEqual(directed.number_of_edges(), 6)
        self.assert_triangle(all_edges, 2)
        self.assert_triangle(main, 2)
        self.assertEqual(preparation["removed_self_loops"], 0)

    def test_triangle_with_one_attachment_round_trip(self):
        self.ring_response(attachments=((1, 4),))
        directed, all_edges, main, preparation = self.read_ring_snapshot()
        self.assertEqual(set(directed), {1, 2, 3, 4})
        self.assertEqual(directed.number_of_edges(), 8)
        for graph in (all_edges, main):
            self.assertEqual(set(graph), set(directed))
            self.assert_triangle(graph, 2)
            self.assertTrue(graph.has_edge(1, 4))
        self.assertEqual(preparation["removed_self_loops"], 0)
        self.assertEqual(preparation["removed_self_loop_edges"], [])

    def test_triangle_with_two_attachments_keeps_both_paths_round_trip(self):
        self.ring_response(attachments=((1, 4), (2, 5)))
        directed, all_edges, main, preparation = self.read_ring_snapshot()
        self.assertEqual(set(directed), {1, 2, 3, 4, 5})
        for graph in (all_edges, main):
            self.assertTrue(nx.is_connected(graph))
            self.assertTrue(graph.has_edge(1, 4))
            self.assertTrue(graph.has_edge(2, 5))
            self.assertTrue(any(
                (1, 3, 0) in edge["source_edges"] and (3, 2, 0) in edge["source_edges"]
                and len(edge["geometry"].coords) == 3
                for edge in graph[1][2].values()
            ))
            self.assertTrue(any((1, 2, 0) in edge["source_edges"] for edge in graph[1][2].values()))
        self.assertEqual(preparation["removed_self_loops"], 0)

    def test_original_self_loop_removed_and_logged_round_trip(self):
        self.ring_response(oneway=True)
        graph_from_polygon = fetch_osm.ox.graph_from_polygon
        geometry = LineString([(37.552, 55.722), (37.552, 55.7215), (37.552, 55.722)])

        def with_loop(*args, **kwargs):
            graph = graph_from_polygon(*args, **kwargs)
            graph.add_edge(1, 1, key=9, osmid=600, length=111.0, oneway=True, reversed=False, geometry=geometry)
            return graph

        with patch.object(fetch_osm.ox, "graph_from_polygon", side_effect=with_loop):
            directed, all_edges, main, preparation = self.read_ring_snapshot()
        self.assertTrue(directed.has_edge(1, 1, 9))
        for graph in (all_edges, main):
            self.assertEqual(nx.number_of_selfloops(graph), 0)
            self.assert_triangle(graph, 1)
        self.assertEqual(preparation["removed_self_loops"], 1)
        self.assertEqual(preparation["removed_self_loop_edges"], [{
            "edge": [1, 1, 9],
            "attributes": {"osmid": 600, "length": 111.0, "oneway": True, "reversed": False,
                           "geometry_wkt": geometry.wkt},
        }])

    def test_no_results_if_second_district_graph_fails_round_trip(self):
        self.use_fake_osm()
        load = fetch_osm.load_road_graphml

        def broken_load(path):
            if path.name == "basmanny.graphml":
                raise ValueError("invalid GraphML")
            return load(path)

        with patch.object(fetch_osm, "load_road_graphml", side_effect=broken_load):
            with self.assertRaisesRegex(ValueError, "invalid GraphML"):
                fetch_osm.build_snapshots(self.root, self.districts)
        self.assert_clean_output()

    def test_rolls_back_all_results_if_last_metadata_publish_fails(self):
        self.use_fake_osm()
        link = fetch_osm.os.link

        def failing_link(source, target):
            if target.name == "basmanny_metadata.json":
                self.assertTrue(all(path.exists() for path in self.outputs() if path != target))
                raise OSError("failed to publish metadata")
            link(source, target)

        with patch.object(fetch_osm.os, "link", side_effect=failing_link):
            with self.assertRaisesRegex(OSError, "failed to publish metadata"):
                fetch_osm.build_snapshots(self.root, self.districts)
        self.assert_clean_output()

    def test_rolls_back_if_metadata_write_fails_partway(self):
        self.use_fake_osm()
        write = Path.write_text

        def failing_write(path, content, **kwargs):
            if path.name == "basmanny_metadata.json":
                self.assertEqual(sum(p.exists() for p in self.outputs()), 7)
                write(path, "{", **kwargs)
                raise OSError("partial metadata write")
            return write(path, content, **kwargs)

        with patch.object(Path, "write_text", failing_write):
            with self.assertRaisesRegex(OSError, "partial metadata write"):
                fetch_osm.build_snapshots(self.root, self.districts)
        self.assert_clean_output()

    def test_cleans_up_partial_first_or_second_graphml_write(self):
        self.use_fake_osm()
        save = fetch_osm.save_road_graphml
        for target in ("khamovniki_directed.graphml", "khamovniki_all_edges.graphml"):
            with self.subTest(target=target):
                def failing_save(graph, filepath):
                    if filepath.name == target:
                        filepath.write_bytes(b"<graphml>")
                        raise OSError("partial GraphML write")
                    save(graph, filepath=filepath)

                with patch.object(fetch_osm, "save_road_graphml", side_effect=failing_save):
                    with self.assertRaisesRegex(OSError, "partial GraphML write"):
                        fetch_osm.build_snapshots(self.root, self.districts)
                self.assert_clean_output()

    def test_rerun_keeps_all_existing_files_and_skips_download(self):
        self.use_fake_osm()
        fetch_osm.build_snapshots(self.root, self.districts)
        before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in self.outputs()}
        self.transport.reset_mock()
        with self.assertRaises(FileExistsError):
            fetch_osm.build_snapshots(self.root, self.districts)
        after = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in self.outputs()}
        self.assertEqual(len(after), 8)
        self.assertEqual(after, before)
        self.transport.assert_not_called()

    def test_competing_result_is_preserved_if_created_after_preflight(self):
        self.use_fake_osm()
        link = fetch_osm.os.link
        existing = fetch_osm.output_paths(self.root, "basmanny")["all_edges"]

        def competing_link(source, target):
            if target == existing:
                target.write_bytes(b"other result")
            link(source, target)

        with patch.object(fetch_osm.os, "link", side_effect=competing_link):
            with self.assertRaises(FileExistsError):
                fetch_osm.build_snapshots(self.root, self.districts)
        self.assertEqual(existing.read_bytes(), b"other result")
        existing.unlink()
        self.assert_clean_output()


if __name__ == "__main__":
    unittest.main()
