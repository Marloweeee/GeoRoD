"""V1.7 split guards. Fixtures check counts only and contain no real examples."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import patch

from georod.protocol import check_split, main


class ProtocolTests(unittest.TestCase):
    def test_manuscript_counts(self):
        for benchmark, split, n in (
            ("rrsisd", "train", 12181), ("rrsisd", "val", 1740),
            ("rrsisd", "test", 3481), ("dior", "test", 7500), ("avvg", "test", 6139),
        ):
            with self.subTest(benchmark=benchmark, split=split):
                rows = [{"id": str(i), "image": "shared.jpg"} for i in range(n)]
                report = check_split(rows, benchmark, split)
                self.assertTrue(report["count_checked"])
                self.assertEqual(report["queries"], n)
                self.assertEqual(report["expected_queries"], n)
                with self.assertRaisesRegex(ValueError, f"expected {n}"):
                    check_split(rows[:-1], benchmark, split)
        with self.assertRaisesRegex(ValueError, "7500.*7422"):
            check_split([{}] * 7422, "dior", "test")

    def test_unknown_sizes_are_not_inferred(self):
        for data in ("dior", "avvg", "custom"):
            for split in ("train", "val", "test") if data == "custom" else ("train", "val"):
                with self.subTest(data=data, split=split):
                    report = check_split([{}], data, split)
                    self.assertFalse(report["count_checked"])
                    self.assertIsNone(report["expected_queries"])

    def test_mistyped_keys_do_not_disable_checks(self):
        with self.assertRaisesRegex(ValueError, "benchmark"):
            check_split([{}], "rrsid", "test")
        with self.assertRaisesRegex(ValueError, "split"):
            check_split([{}], "dior", "testing")

    @patch("georod.dataset.grounding.load_records", return_value=[{}])
    def test_cli_reports_unchecked_and_rejects_bad_count(self, load_records):
        args = ["--data", "fixture.jsonl", "--split", "test", "--benchmark"]
        out, err = StringIO(), StringIO()
        with redirect_stdout(out):
            main(args + ["custom"])
        self.assertFalse(json.loads(out.getvalue())["count_checked"])
        with redirect_stderr(err), self.assertRaises(SystemExit) as exit_:
            main(args + ["rrsisd"])
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("expected 3481", err.getvalue())
        self.assertEqual(load_records.call_count, 2)


if __name__ == "__main__":
    unittest.main()
