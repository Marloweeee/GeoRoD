"""CLI and Swift interoperability checks using temporary synthetic annotations."""

import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from importlib.util import find_spec

if find_spec("PIL"):
    from PIL import Image

from georod.data import convert


TOOLS = Path(__file__).resolve().parents[1] / "tools" / "data"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@unittest.skipUnless(find_spec("PIL"), "converter fixtures require Pillow")
class ConverterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name).resolve()
        self.images = self.src / "images"
        self.images.mkdir()
        Image.new("RGB", (100, 40)).save(self.images / "a.jpg")
        self.out = self.src / "swift"

    def run_cli(self, dataset, *options, error=None):
        result = subprocess.run(
            [sys.executable, "-B", TOOLS / f"convert_{dataset}_to_jsonl.py",
             "--src-dir", self.src, "--image-prefix", self.images, "--out-dir", self.out, *options],
            capture_output=True, text=True, check=False,
        )
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)

    def check_record(self, split, sample_id, expression, pixels, norm):
        source = self.out / f"{split}.jsonl"
        row = read_rows(source)[0]
        self.assertEqual(row["sample_id"], sample_id)
        self.assertEqual(row["solution"]["arguments"]["coordinate"], pixels)
        self.assertEqual(json.loads(row["messages"][2]["content"]), {"bbox_2d": norm})
        self.assertEqual(row["images"], str(self.images / "a.jpg"))
        dest = self.src / f"{split}.jsonl"
        convert("from-swift", source, dest, self.images)
        example = read_rows(dest)[0]
        self.assertEqual(example["query"], expression)
        self.assertEqual(example["image"], "images/a.jpg")
        self.assertEqual(example["bbox_2d"], norm)
        self.assertEqual(example["bbox_xyxy"], pixels)
        return json.loads(row["additional_paras"])

    def rrsisd_inputs(self):
        inst = {
            "images": [{"id": 1, "width": 100, "height": 40}],
            "categories": [{"id": 2, "name": "pond"}],
            "annotations": [{"id": 3, "image_id": 1, "bbox": [11.9, 6.9, 30.8, 42]}],
        }
        (self.src / "instances.json").write_text(json.dumps(inst), encoding="utf-8")
        return {"ann_id": 3, "image_id": 1, "category_id": 2, "ref_id": 9, "file_name": "a.jpg",
                "sentences": [{"sent": "west pond"}, {"sent": "other"}], "split": "train"}

    def test_rrsisd_trusted_input_and_truncation(self):
        ref = self.rrsisd_inputs()
        (self.src / "refs(unc).p").write_bytes(pickle.dumps([ref]))
        self.run_cli("rrsisd", error="--trust-pickle")
        self.assertFalse(self.out.exists())
        self.run_cli("rrsisd", "--trust-pickle", "--also-all")
        meta = self.check_record("rs_train", 100003, "west pond", [11, 6, 30, 40], [110, 150, 300, 1000])
        self.assertEqual(meta["ref_id"], 9)
        self.assertEqual(read_rows(self.out / "rs_train.jsonl"), read_rows(self.out / "rs_all.jsonl"))

    def test_rrsisd_json_duplicate_ids_and_path_validation(self):
        ref = self.rrsisd_inputs()
        path = self.src / "refs.json"
        path.write_text(json.dumps([dict(ref, file_name="../a.jpg")]), encoding="utf-8")
        self.run_cli("rrsisd", error="outside --image-prefix")
        path.write_text(json.dumps([ref, dict(ref, ref_id=10)]), encoding="utf-8")
        self.run_cli("rrsisd", error="Duplicate sample ID")
        self.run_cli("rrsisd", "--sample-id-source", "ref_id")
        self.assertEqual([r["sample_id"] for r in read_rows(self.out / "rs_train.jsonl")],
                         [100009, 100010])

    def test_rrsisd_bad_join_and_collapsed_boxes(self):
        ref = self.rrsisd_inputs()
        (self.src / "refs.json").write_text(json.dumps([ref]), encoding="utf-8")
        path = self.src / "instances.json"
        inst = json.loads(path.read_text(encoding="utf-8"))
        ann = inst["annotations"][0]
        ann["image_id"] = 2
        path.write_text(json.dumps(inst), encoding="utf-8")
        self.run_cli("rrsisd", error="Image mismatch")
        ann.update(image_id=1, bbox=[120, 1, 150, 2])
        path.write_text(json.dumps(inst), encoding="utf-8")
        self.run_cli("rrsisd", error="No visible box")
        inst["images"][0]["width"] = 2000
        Image.new("RGB", (2000, 40)).save(self.images / "a.jpg")
        ann["bbox"] = [0, 0, 1, 20]
        path.write_text(json.dumps(inst), encoding="utf-8")
        self.run_cli("rrsisd", error="collapses after normalization")
        self.assertFalse(self.out.exists())

    def test_dior_requires_a_referring_expression(self):
        directory = self.src / "Annotations"
        directory.mkdir()
        xml = directory / "a.xml"
        for tag in ("", "<description>  </description>"):
            with self.subTest(tag=tag):
                xml.write_text("<annotation><filename>a.jpg</filename><size><width>100</width>"
                               f"<height>40</height></size><object><name>ship</name>{tag}"
                               "<bndbox><xmin>5</xmin><ymin>9</ymin><xmax>10</xmax>"
                               "<ymax>24</ymax></bndbox></object></annotation>")
                self.run_cli("rsvg_dior", error=f"Missing or empty <description> in {xml}, object 0")
                self.assertFalse(self.out.exists())

    def test_rsvg_dior_object_splits_and_rounding(self):
        directory = self.src / "Annotations"
        directory.mkdir()
        obj = ("<object><name>ship</name><description>ship</description><bndbox><xmin>5.8</xmin><ymin>9</ymin>"
               "<xmax>110</xmax><ymax>24</ymax></bndbox></object>")
        for name, count in (("b.xml", 1), ("a.xml", 2)):
            xml = ("<annotation><filename>a.jpg</filename><size><width>100</width>"
                   f"<height>40</height></size>{obj * count}</annotation>")
            (directory / name).write_text(xml, encoding="utf-8")
        for split, ids in (("train", "2"), ("val", "0"), ("test", "1\n0")):
            (self.src / f"{split}.txt").write_text(ids, encoding="utf-8")
        self.run_cli("rsvg_dior", error="exactly once")
        self.assertFalse(self.out.exists())
        (self.src / "test.txt").write_text("1", encoding="utf-8")
        self.run_cli("rsvg_dior", error="Duplicate example across splits")
        self.assertFalse(self.out.exists())
        for name, labels in (("a.xml", ["small ship", "ship"]), ("b.xml", ["blue ship"])):
            path = directory / name
            text = path.read_text()
            for label in labels:
                text = text.replace("<description>ship</description>", f"<description>{label}</description>", 1)
            path.write_text(text)
        self.run_cli("rsvg_dior")
        meta = self.check_record("rsvg_test", 300001, "ship", [6, 9, 100, 24], [60, 225, 1000, 600])
        self.assertEqual((meta["object_index"], meta["image_id"]), (1, "a"))
        self.assertEqual(len(read_rows(self.out / "rsvg_all.jsonl")), 3)

    def test_avvg_clipping_stats_and_overwrite_protection(self):
        directory = self.src / "metainfo"
        directory.mkdir()
        row = {"question": "blue car", "image_id": "a.jpg", "question_id": 9,
               "bbox": [-4, 6.8, 104, 39], "poly": [[0, 7], [99, 39]]}
        train = [row, dict(row, bbox=[1, 2]), dict(row, image_id="missing.jpg"),
                 dict(row, bbox=[5, 7, 5, 9]), dict(row, question=" ")]
        (directory / "avvg_train.jsonl").write_text("\n".join(map(json.dumps, train)), encoding="utf-8")
        (directory / "avvg_test.jsonl").write_text(json.dumps(row), encoding="utf-8")
        self.run_cli("avvg_refgeo", error="Duplicate example across splits")
        self.assertFalse(self.out.exists())
        train[0] = dict(row, question="red car", question_id=10)
        (directory / "avvg_train.jsonl").write_text("\n".join(map(json.dumps, train)), encoding="utf-8")
        self.run_cli("avvg_refgeo")
        meta = self.check_record("avvg_test", 400001, "blue car", [0, 7, 100, 39], [0, 175, 1000, 975])
        self.assertTrue(meta["bbox_was_clipped"])
        self.assertEqual(meta["raw_bbox"], row["bbox"])
        self.assertEqual(meta["raw_poly"], row["poly"])
        stats = json.loads((self.out / "convert_stats.json").read_text(encoding="utf-8"))
        self.assertEqual(stats["all"]["written_rows"], 2)
        for key in ("written_rows", "clipped_rows", "missing_image", "bad_bbox_format",
                    "invalid_after_clip", "empty_question"):
            self.assertEqual(stats["splits"]["train"][key], 1)
        sentinel = self.out / "avvg_train.jsonl"
        sentinel.write_text("keep", encoding="utf-8")
        self.run_cli("avvg_refgeo", error="Refusing to overwrite")
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
