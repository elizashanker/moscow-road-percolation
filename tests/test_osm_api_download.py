"""Прямой источник должен отбирать те же автомобильные дороги."""

from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("osmnx"), "download requires the geo extra")
class MapApiDownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        sys.path.insert(0, scripts)
        cls.addClassCleanup(sys.path.remove, scripts)
        import osm_api_download
        cls.download = osm_api_download

    def test_filters_roads_preserves_components_and_reuses_saved_response(self):
        from shapely.geometry import box
        payload = b'''<osm version="0.6">
          <node id="1" lat="0.0001" lon="0.0001"/>
          <node id="2" lat="0.0001" lon="0.0009"/>
          <node id="3" lat="0.0009" lon="0.0001"/>
          <node id="4" lat="0.0009" lon="0.0009"/>
          <way id="10"><nd ref="1"/><nd ref="2"/><tag k="highway" v="residential"/><tag k="oneway" v="yes"/></way>
          <way id="11"><nd ref="3"/><nd ref="4"/><tag k="highway" v="primary"/></way>
          <way id="12"><nd ref="2"/><nd ref="3"/><tag k="highway" v="footway"/></way>
          <way id="13"><nd ref="2"/><nd ref="3"/><tag k="highway" v="service"/></way>
          <way id="14"><nd ref="2"/><nd ref="3"/><tag k="highway" v="residential"/><tag k="access" v="private"/></way>
        </osm>'''
        response = Mock(status_code=200, content=payload, url="https://api.openstreetmap.org/api/0.6/map?bbox=test")
        session = Mock()
        session.headers = {}
        session.get.return_value = response
        with TemporaryDirectory() as temporary, patch.object(self.download.requests, "Session", return_value=session), \
                patch.object(self.download.time, "sleep"):
            graph, metadata = self.download.download_area(box(0, 0, 0.001, 0.001), temporary)
            self.assertEqual(set(graph), {1, 2, 3, 4})
            self.assertEqual(graph.number_of_edges(), 3)
            self.assertFalse(graph.has_edge(2, 1))
            self.assertFalse(graph.has_edge(2, 3))
            self.assertEqual(len(metadata["requests"]), 1)
            self.download.download_area(box(0, 0, 0.001, 0.001), temporary)
            self.assertEqual(session.get.call_count, 1)


if __name__ == "__main__":
    unittest.main()
