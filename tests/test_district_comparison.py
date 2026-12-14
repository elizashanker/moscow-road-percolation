from pathlib import Path
import unittest

from scripts.compare_districts import comparison_rows, states_by_length


def trajectory(lengths):
    return [
        dict(removed_length_fraction=length, q_requested=i / 4, q=i / 4,
             s1=1 - i / 5, s2=i / 10)
        for i, length in enumerate(lengths)
    ]


class DistrictComparisonTests(unittest.TestCase):
    def test_selects_last_observed_state_within_budget_including_ties(self):
        rows = list(states_by_length(trajectory([0, 0.1, 0.1, 0.6, 1]), [0, 0.1, 0.5, 0.6, 1]))
        self.assertEqual([row["q"] for row in rows], [0, 0.5, 0.5, 0.75, 1])
        self.assertEqual([row["achieved_length_fraction"] for row in rows], [0, 0.1, 0.1, 0.6, 1])
        self.assertAlmostEqual(rows[2]["length_fraction_gap"], 0.4)
        self.assertAlmostEqual(rows[2]["s1"], 0.6)

    def test_rejects_nonmonotone_and_nonfinite_lengths(self):
        for lengths in ([0, 0.5, 0.4], [0, float("nan")], [0.1, 0.5]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                list(states_by_length(trajectory(lengths), [0.5]))

    def test_rejects_unordered_or_invalid_budgets(self):
        for budgets in ([0.8, 0.4], [0.5, 0.5], [1.01]):
            with self.subTest(budgets=budgets), self.assertRaises(ValueError):
                list(states_by_length(trajectory([0, 1]), budgets))

    def test_summaries_keep_both_achieved_fractions(self):
        rows = list(comparison_rows(Path(__file__).resolve().parents[1] / "reports/tables"))
        self.assertEqual(len(rows), 102)
        row = next(row for row in rows if row["scenario"] == "random" and row["q_requested"] == "0.50")
        self.assertEqual(float(row["khamovniki_q"]), 0.5)
        self.assertAlmostEqual(float(row["basmanny_q"]), 606 / 1213)
