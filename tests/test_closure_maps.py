"""Карты должны показывать тот же опыт, который записан в CSV."""

from pathlib import Path
from importlib.util import find_spec
import sys
import unittest

import networkx as nx
from road_percolation.simulation import curve, random_order


@unittest.skipUnless(all(find_spec(name) for name in ("shapely", "numpy", "matplotlib")),
                     "maps require the geo extra")
class ClosureMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        sys.path.insert(0, scripts)
        cls.addClassCleanup(sys.path.remove, scripts)
        import plot_closure_maps
        from shapely.geometry import box
        cls.maps = plot_closure_maps
        cls.polygon = box(0, 0, 1, 1)

    def test_zero_peak_is_not_presented_as_internal_threshold(self):
        summary = [dict(q_requested=i / 10, mean_s2=1 / (i + 1)) for i in range(11)]
        stages, peaks, boundary = self.maps.choose_stages(summary)
        self.assertEqual(stages, [0, 1, 6])
        self.assertEqual(peaks, [0])
        self.assertTrue(boundary)

    def test_plateau_keeps_candidates_and_uses_first(self):
        summary = [dict(q_requested=i / 10, mean_s2=int(i in (3, 4))) for i in range(11)]
        stages, peaks, boundary = self.maps.choose_stages(summary)
        self.assertEqual(stages, [0, 3, 8])
        self.assertEqual(peaks, [3, 4])
        self.assertFalse(boundary)

    def test_representative_run_uses_median_and_deterministic_tie(self):
        rows = [dict(run=str(i), q_requested=str(q), s1=str(s))
                for i, s in [(3, 0.7), (2, 0.3), (1, 0.3), (4, 0.7)] for q in (0, 0.5, 1)]
        selected = self.maps.choose_run(rows, 0.5)
        self.assertEqual([r["run"] for r in selected], ["1"] * 3)
        self.assertEqual([float(r["q_requested"]) for r in selected], [0, 0.5, 1])

    def test_reconstruction_checks_metrics_and_preserves_isolates(self):
        graph = nx.MultiGraph()
        graph.add_edge(1, 2, length=10.0)
        graph.add_edge(1, 2, length=20.0)
        graph.add_node(3)
        order = random_order(graph, 71)
        rows = [dict(seed="71", **{k: str(v) for k, v in row.items()})
                for row in curve(graph, order, [0, 0.5, 1])]
        _, _, restored = self.maps.restore_experiment(graph, self.polygon, rows, "random")
        self.assertEqual(restored[-1]["components"], 3)
        self.assertEqual(graph.number_of_edges(), 2)
        rows[1]["s1"] = "0.99"
        with self.assertRaisesRegex(ValueError, "не воспроизводится"):
            self.maps.restore_experiment(graph, self.polygon, rows, "random")


if __name__ == "__main__":
    unittest.main()
