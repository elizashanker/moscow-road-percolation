import csv
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from scripts.check_reproduction import compare_tables, verify_hash


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.reference, self.rerun = root / "reference", root / "rerun"
        for directory in (self.reference, self.rerun):
            directory.mkdir()
        self.filename = "pilot_test_local.csv"
        seed = Random(31).getrandbits(64)
        self.rows = [
            dict(district="test", scenario="local", run=1, seed=seed, center_x_m=100,
                 center_y_m=200, q_requested=q, q=q, removed_edges=count, removed_length_m=10 * count,
                 removed_length_fraction=q, s1=s1, s2=s2, components=count + 1)
            for q, count, s1, s2 in [(0, 0, 1, 0), (1, 1, 0.5, 0.5)]
        ]
        self.write_rows(self.reference, self.rows)
        digest = sha256((self.reference / self.filename).read_bytes()).hexdigest()
        self.manifest = {
            "mode": "pilot", "repetitions": 1, "q_requested": [0, 1],
            "config": {"districts": [{"slug": "test"}],
                       "experiment": {"master_seed": 31, "scenarios": ["local"]}},
            "districts": {"test": {"nodes": 2, "edges": 1, "total_length_m": 10}},
            "tables": {self.filename: {"sha256": digest, "rows": 2}},
        }

    def write_rows(self, folder, rows, terminator="\n"):
        with (folder / self.filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.rows[0].keys(), lineterminator=terminator)
            writer.writeheader()
            writer.writerows(rows)

    def test_exact_and_numeric_matches(self):
        self.write_rows(self.rerun, self.rows)
        result = compare_tables(self.manifest, self.reference, self.rerun)
        self.assertEqual(result[self.filename], "побайтовое совпадение")
        rows = [dict(row, center_x_m=100.000000001) for row in reversed(self.rows)]
        self.write_rows(self.rerun, rows, "\r\n")
        result = compare_tables(self.manifest, self.reference, self.rerun)
        self.assertEqual(result[self.filename], "численное совпадение при разных байтах")

    def test_detects_corrupted_file(self):
        path = self.reference / self.filename
        path.write_bytes(path.read_bytes() + b"damage")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_hash(path, self.manifest["tables"][self.filename]["sha256"])

    def test_detects_changed_result(self):
        self.write_rows(self.rerun, [self.rows[0], dict(self.rows[1], s2=0)])
        with self.assertRaisesRegex(ValueError, "s2"):
            compare_tables(self.manifest, self.reference, self.rerun)

    def test_rejects_missing_duplicate_and_wrong_seed(self):
        for rows in ([self.rows[0]], [self.rows[0]] * 2, [dict(row, seed=1) for row in self.rows]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.write_rows(self.rerun, rows)
                compare_tables(self.manifest, self.reference, self.rerun)
