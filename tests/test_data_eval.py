"""Small, local tests for data exchange and the evaluation protocol."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from georod.data import convert, load_records, normalize_box
from georod.evaluate import evaluate, load_predictions

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def box(right=1000):
    return json.dumps({"bbox_2d": [0, 0, right, 1000]})


class LocalSplit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.image = self.root / "images" / "scene.png"
        self.image.parent.mkdir()
        shutil.copy(EXAMPLES / "images/scene.png", self.image)
        self.row = {"id": "a", "image": "images/scene.png", "query": "the tile",
                    "bbox_2d": [0, 0, 1000, 1000]}
        self.data = self.write("data", self.row)

    def write(self, name, *rows):
        path = self.root / (name + ".jsonl")
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path


class DataTests(LocalSplit):
    def test_load_records(self):
        self.assertEqual(load_records(self.data), [dict(self.row, image=str(self.image))])
        self.assertEqual(len(load_records(EXAMPLES / "queries.jsonl")), 4)

    def test_reject_mismatched_image_size(self):
        source = self.write("bad_dimensions", dict(self.row, image_size=[400, 320],
                                                   bbox_xyxy=[18, 16, 66, 56]))
        with self.assertRaisesRegex(ValueError, "file dimensions"):
            convert("normalize", source, self.root / "converted.jsonl")
        self.assertFalse((self.root / "converted.jsonl").exists())

    def test_reject_bad_rows(self):
        for change in ({"id": 3}, {"query": " "}, {"image": str(self.image)},
                       {"image": "../scene.png"}, {"image": "C:/scene.png"},
                       {"image": "not-here.png"}, {"bbox_2d": [0, 0, 1001, 1]},
                       {"bbox_2d": [0.0, 1, 2, 3]}, {"bbox_2d": [True, 1, 2, 3]},
                       {"bbox_2d": [2, 1, 2, 3]}, {"bbox_2d": [0, -1, 1, 2]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_records(self.write("bad", dict(self.row, **change)))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_records(self.write("duplicate", self.row, self.row))
        with self.assertRaisesRegex(ValueError, "no records"):
            load_records(self.write("empty"))

    def test_no_escape_through_symlink(self):
        link = self.root / "link.png"
        try:
            link.symlink_to(EXAMPLES / "images/scene.png")
        except OSError:
            self.skipTest("symlink creation unavailable")
        with self.assertRaisesRegex(ValueError, "outside"):
            load_records(self.write("external", dict(self.row, image=link.name)))

    def test_floor_and_reject_collapsed_boxes(self):
        self.assertEqual(normalize_box([1, 2, 3, 7], [3, 7]), [333, 285, 1000, 1000])
        for size in ([2000, 7], [0, 7], [True, 7], [7], [1, 1]):
            with self.subTest(size=size), self.assertRaises(ValueError):
                normalize_box([0, 1, 1, 2], size)

    def test_swift_round_trip_and_size_inference(self):
        swift = self.root / "swift.jsonl"
        restored = self.root / "restored.jsonl"
        convert("to-swift", self.data, swift)
        record = json.loads(swift.read_text(encoding="utf-8"))
        self.assertEqual(record["additional_paras"]["image_size"], [200, 160])
        self.assertEqual(record["solution"]["arguments"]["coordinate"], [0, 0, 200, 160])
        self.assertEqual(record["images"], [{"path": self.row["image"]}])
        self.assertEqual(record["messages"][0]["content"].count("<image>"), 1)
        convert("from-swift", swift, restored)
        self.assertEqual(load_records(restored)[0]["bbox_2d"], self.row["bbox_2d"])
        with self.assertRaises(FileExistsError):
            convert("to-swift", self.data, swift)

    def test_original_swift_format_and_pixel_priority(self):
        source = {
            "sample_id": 17, "images": str(self.image),
            "additional_paras": json.dumps({"image_size": [200, 160]}),
            "solution": {"arguments": {"coordinate": [0, 1, 200, 159]}},
            "messages": [
                {"role": "system", "content": "..."},
                {"role": "user", "content": "Locate the tile, output its bbox coordinates using JSON format."},
                {"role": "assistant", "content": box()},
            ],
        }
        path = self.write("legacy", source)
        canonical = self.root / "normalized.jsonl"
        with self.assertRaises(ValueError):
            convert("from-swift", path, canonical)
        convert("from-swift", path, canonical, self.root)
        row = load_records(canonical)[0]
        self.assertEqual((row["id"], row["query"]), ("17", "the tile"))
        self.assertEqual(row["bbox_2d"], [0, 6, 1000, 993])
        export = self.root / "export.jsonl"
        convert("to-swift", canonical, export)
        record = json.loads(export.read_text(encoding="utf-8"))
        self.assertEqual(record["solution"]["arguments"]["coordinate"], row["bbox_xyxy"])
        self.assertEqual(json.loads(record["messages"][-1]["content"])["bbox_2d"], row["bbox_2d"])
        other = dict(source, sample_id=18, images="moved/scene.png")
        with self.assertRaisesRegex(ValueError, "same file"):
            convert("from-swift", self.write("clash", source, other), self.root / "out", self.image.parent)


class EvaluationTests(LocalSplit):
    def test_raw_rows_and_budget(self):
        row = {"id": "a", "greedy": "  malformed ", "samples": ["", box()], "run": "toy"}
        rows, budget = load_predictions({"a": self.row["bbox_2d"]}, self.write("raw", row))
        self.assertEqual((rows, budget), ({"a": row}, 2))
        minimal = {"id": "a", "greedy": box()}
        self.assertEqual(load_predictions({"a": None}, self.write("raw", minimal)), ({"a": minimal}, 0))

    def test_strict_thresholds_unparseable_and_id_order(self):
        ids = ["a", "b", "c", "d", "e", "f"]
        data = self.write("query", *(dict(self.row, id=k) for k in ids))
        responses = [box(n) for n in range(500, 1000, 100)] + ["invalid"]
        rows = [{"id": k, "greedy": s} for k, s in zip(ids, responses)]
        result = evaluate(data, self.write("predictions", *reversed(rows)))
        self.assertNotIn("G", result)
        self.assertAlmostEqual(result["mIoU"], 350 / 6)
        for n in range(5, 10):
            self.assertAlmostEqual(result[f"Pr@0.{n}"], 100 * (9 - n) / 6)

    def test_greedy_excluded_and_negative_gaps(self):
        pred = self.write("pred", {"id": "a", "greedy": box(), "samples": ["?", box(500)]})
        result = evaluate(self.data, pred)
        self.assertEqual(result["Pass@2"], 0)
        self.assertEqual(result["best_of_G_mIoU"], 50)
        self.assertEqual(result["gap_iou_pp"], -50)
        self.assertEqual(result["gap_acc_pp"], -100)

    def test_errors_never_shrink_denominator(self):
        data = self.write("two", self.row, dict(self.row, id="b"))
        a = {"id": "a", "greedy": box()}
        b = dict(a, id="b")
        for rows in ([a], [a, a], [a, b, dict(a, id="c")], [a, dict(b, greedy=None)],
                     [a, dict(b, samples=[box()])], [a, dict(b, samples=[None])]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate(data, self.write("pred", *rows))
        pred = self.write("pred", a, b)
        with self.assertRaisesRegex(ValueError, "baseline"):
            evaluate(data, pred, pred)

    def test_examples_cover_all_fixed_groups(self):
        result = evaluate(EXAMPLES / "queries.jsonl", EXAMPLES / "predictions.jsonl",
                          EXAMPLES / "baseline.jsonl")
        self.assertEqual(result["Pr@0.5"], 50)
        self.assertEqual(result["Pass@8"], 75)
        self.assertEqual(result["gap_acc_pp"], 25)
        table = result["table_viii"]
        self.assertEqual(table["overall"], {"queries": 4, "correct": 2, "Pr@0.5": 50})
        self.assertEqual((table["recovered"], table["lost"], table["net_gain"]), (1, 1, 0))
        for name, group in table["groups"].items():
            self.assertEqual(group["queries"], 1)
            self.assertEqual(group["Pr@0.5"], 100 if name.endswith("_hit") else 0)

    def test_weighted_overall_and_empty_group(self):
        data = self.write("three", *(dict(self.row, id=k) for k in "abc"))
        pred = self.write("pred", *({"id": k, "greedy": box() if k == "a" else ""} for k in "abc"))
        base = self.write("base", *({"id": k, "greedy": box() if k == "a" else "",
                                   "samples": [box()]} for k in "cba"))
        table = evaluate(data, pred, base)["table_viii"]
        self.assertAlmostEqual(table["overall"]["Pr@0.5"], 100 / 3)
        self.assertIsNone(table["groups"]["recovery_sample_miss"]["Pr@0.5"])
        self.assertEqual(table["groups"]["retention_sample_hit"]["correct"], 1)


if __name__ == "__main__":
    unittest.main()
