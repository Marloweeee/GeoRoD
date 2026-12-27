"""AVVG-refGeo to Swift JSONL, adapted from QRPO's convert_avvg_refgeo_to_jsonl.py.

Adds explicit local paths, bounds checks and protection against accidental overwrites.
"""

import json

from PIL import Image

from _common import clip_xyxy, converter_parser, image_path, make_record, write_splits


def convert_split(src_path, split, image_prefix, sample_id_offset, ref_id_start, size_cache):
    records = []
    stats = {
        "source_rows": 0, "written_rows": 0, "unique_images": 0, "clipped_rows": 0,
        "missing_image": 0, "bad_bbox_format": 0, "invalid_after_clip": 0, "empty_question": 0,
    }
    image_ids = set()
    with src_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            stats["source_rows"] += 1
            image_id = row.get("image_id")
            if not image_id:
                stats["missing_image"] += 1
                continue
            image_ids.add(image_id)
            path = image_path(image_prefix, image_id)
            if not path.is_file():
                stats["missing_image"] += 1
                continue

            if path not in size_cache:
                with Image.open(path) as image:
                    size_cache[path] = list(image.size)
            size = size_cache[path]
            raw_bbox = row.get("bbox")
            try:
                bbox = clip_xyxy(raw_bbox, size)
            except ValueError:
                stats["bad_bbox_format"] += 1
                continue
            if bbox is None:
                stats["invalid_after_clip"] += 1
                continue
            question = row.get("question")
            if not isinstance(question, str) or not question.strip():
                stats["empty_question"] += 1
                continue

            clipped = list(map(round, raw_bbox)) != bbox
            ref_id = ref_id_start + len(records)
            records.append(make_record(
                path, size, bbox, question, sample_id_offset + ref_id,
                {
                    "platform": "uav", "category": "car", "ref_id": ref_id,
                    "source_dataset": "AVVG-refGeo", "source_split": split, "image_id": image_id,
                    "question_id": row.get("question_id"), "raw_bbox": raw_bbox,
                    "raw_poly": row.get("poly"), "bbox_was_clipped": clipped,
                },
            ))
            stats["clipped_rows"] += int(clipped)
    stats["written_rows"] = len(records)
    stats["unique_images"] = len(image_ids)
    return records, stats


def main():
    parser = converter_parser("Convert AVVG-refGeo vehicle expressions to Swift JSONL.", 400000)
    args = parser.parse_args()
    if not args.image_prefix.is_dir():
        parser.error("--image-prefix must point to a local image directory")
    size_cache = {}
    splits = {}
    all_records = []
    stats = {
        "src_dir": str(args.src_dir), "image_prefix": str(args.image_prefix),
        "out_dir": str(args.out_dir), "sample_id_offset": args.sample_id_offset, "splits": {},
    }
    for split in ("train", "test"):
        src_path = args.src_dir / "metainfo" / f"avvg_{split}.jsonl"
        records, counts = convert_split(
            src_path, split, args.image_prefix, args.sample_id_offset, len(all_records), size_cache
        )
        splits[split] = records
        all_records.extend(records)
        stats["splits"][split] = counts
    splits["all"] = all_records
    stats["all"] = {
        "written_rows": len(all_records),
        "unique_images": len({json.loads(r["additional_paras"])["image_id"] for r in all_records}),
        "sample_id_min": all_records[0]["sample_id"] if all_records else None,
        "sample_id_max": all_records[-1]["sample_id"] if all_records else None,
    }
    write_splits(args.out_dir, "avvg", splits, stats)


if __name__ == "__main__":
    main()
