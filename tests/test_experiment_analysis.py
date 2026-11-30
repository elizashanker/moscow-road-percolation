from importlib.util import find_spec
from pathlib import Path
import sys
import unittest


@unittest.skipUnless(find_spec("numpy"), "analysis requires the geo extra")
class ExperimentAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        sys.path.insert(0, scripts)
        cls.addClassCleanup(sys.path.remove, scripts)

    def test_bootstrap_keeps_points_from_one_realization_together(self):
        import numpy as np
        from analyze_experiments import bootstrap

        qs = [0.0, 0.25, 0.5, 0.75, 1.0]
        profiles = [[0.0, 0.3, 0.3, 0.0, 0.0], [0.0, 0.1, 0.1, 0.0, 0.0]]
        curves = [
            [{"q_requested": q, "q": q, "s1": 0.6, "s2": value} for q, value in zip(qs, profile)]
            for profile in profiles
        ]
        summary, threshold = bootstrap(curves, 200, np.random.default_rng(41))
        for key in ("s2_lower_95", "s2_upper_95"):
            self.assertEqual(summary[1][key], summary[2][key])
        self.assertEqual(threshold["q_star_candidates"], "0.25 0.5")
        self.assertEqual((threshold["q_star_lower_95"], threshold["q_star_upper_95"]), (0.25, 0.5))
        self.assertTrue(threshold["unstable"])

    def test_requested_grid_contains_endpoints_without_duplicates(self):
        from run_experiments import fraction_grid

        self.assertEqual(fraction_grid(0.3), [0.0, 0.3, 0.6, 0.9, 1.0])
        self.assertEqual(fraction_grid(0.5), [0.0, 0.5, 1.0])
