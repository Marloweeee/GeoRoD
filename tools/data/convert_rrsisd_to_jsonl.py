"""RRSIS-D to Swift JSONL, adapted from QRPO's convert_rrsisd_to_jsonl.py.

Adds explicit local paths, JSON references, pickle opt-in and validation.
"""

import json
import pickle

from _common import clip_xyxy, converter_parser, image_path, make_record, write_splits


def main():
    parser = converter_parser("Convert RRSIS-D referring expressions to Swift JSONL.", 100000)
    parser.add_argument("--also-all", "--also_all", action="store_true")
    parser.add_argument("--sample-id-source", choices=("ann_id", "ref_id"), default="ann_id")
    parser.add_argument("--trust-pickle", action="store_true",
                        help="Read refs(unc).p instead of refs.json. Only for trusted files. "
                             "Unpickling can execute arbitrary code.")
    args = parser.parse_args()

    if args.trust_pickle:
        with (args.src_dir / "refs(unc).p").open("rb") as stream:
            refs = pickle.load(stream)
    else:
        path = args.src_dir / "refs.json"
        if not path.is_file():
            parser.error("Provide refs.json or use --trust-pickle only for trusted refs(unc).p. "
                         "Unpickling can execute arbitrary code.")
        refs = json.loads(path.read_text(encoding="utf-8"))
    inst = json.loads((args.src_dir / "instances.json").read_text(encoding="utf-8"))
    ann_by_id = {a["id"]: a for a in inst["annotations"]}
    img_by_id = {im["id"]: im for im in inst["images"]}
    cat_by_id = {c["id"]: c["name"] for c in inst["categories"]}
    if len(ann_by_id) != len(inst["annotations"]) or len(img_by_id) != len(inst["images"]):
        parser.error("Duplicate annotation or image ID in instances.json")

    splits = {}
    seen_ids = set()
    skipped = 0
    for ref in refs:
        ann = ann_by_id.get(ref["ann_id"])
        img = img_by_id.get(ref["image_id"])
        if ann is None or img is None:
            skipped += 1
            continue
        if ann.get("image_id", img["id"]) != img["id"]:
            parser.error(f"Image mismatch for annotation {ann['id']}")
        if not ref.get("sentences"):
            parser.error(f"Missing sentence for reference {ref['ref_id']}")
        split = ref["split"]
        if split not in ("train", "val", "test"):
            parser.error(f"Unknown RRSIS-D split: {split!r}")
        sample_id = args.sample_id_offset + ref[args.sample_id_source]
        if sample_id in seen_ids:
            parser.error(f"Duplicate sample ID {sample_id}. For shared annotations use "
                         "--sample-id-source ref_id with unique reference IDs.")
        seen_ids.add(sample_id)

        # The source instances.json uses pixel xyxy, despite its COCO-style layout.
        size = [img["width"], img["height"]]
        bbox = clip_xyxy(ann["bbox"], size, truncate=True)
        record = make_record(
            image_path(args.image_prefix, ref["file_name"]), size, bbox,
            ref["sentences"][0]["sent"], sample_id,
            {"platform": "satellite", "category": cat_by_id.get(ref["category_id"], "unknown"),
             "ref_id": ref["ref_id"]},
        )
        splits.setdefault(split, []).append(record)

    if not splits:
        parser.error("No usable RRSIS-D references")
    if args.also_all:
        splits["all"] = [record for records in splits.values() for record in records]
    write_splits(args.out_dir, "rs", splits)
    if skipped:
        print(f"Skipped {skipped} references with missing annotation or image metadata")


if __name__ == "__main__":
    main()
