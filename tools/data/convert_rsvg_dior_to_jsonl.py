"""RSVG-DIOR to Swift JSONL, adapted from QRPO's convert_rsvg_dior_to_jsonl.py.

Adds explicit local paths and checks for overlapping object splits and invalid boxes.
"""

import xml.etree.ElementTree as ET

from _common import clip_xyxy, converter_parser, image_path, make_record, write_splits


def parse_xml_records(xml_path, image_prefix, sample_id_offset, ref_id_start):
    root = ET.parse(xml_path).getroot()
    filename = (root.findtext("filename") or "").strip() or f"{xml_path.stem}.jpg"
    try:
        size = [int(float(root.findtext(f"size/{axis}"))) for axis in ("width", "height")]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Missing or invalid <size> in {xml_path}") from exc
    path = image_path(image_prefix, filename)

    records = []
    for object_index, obj in enumerate(root.findall("object")):
        category = (obj.findtext("name") or "").strip() or "unknown"
        description = (obj.findtext("description") or "").strip()
        if not description:
            raise ValueError(f"Missing or empty <description> in {xml_path}, object {object_index}")
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"Missing <bndbox> in {xml_path}, object {object_index}")
        bbox = [float(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
        ref_id = ref_id_start + object_index
        records.append(make_record(
            path, size, clip_xyxy(bbox, size), description, sample_id_offset + ref_id,
            {"platform": "satellite", "category": category, "ref_id": ref_id,
             "source_dataset": "RSVG-DIOR", "image_id": xml_path.stem, "object_index": object_index},
        ))
    return records


def main():
    parser = converter_parser("Convert RSVG-DIOR object annotations to Swift JSONL.", 300000)
    args = parser.parse_args()
    records = []
    for xml_path in sorted((args.src_dir / "Annotations").glob("*.xml")):
        records.extend(parse_xml_records(
            xml_path, args.image_prefix, args.sample_id_offset, len(records)
        ))
    if not records:
        parser.error("No objects found under Annotations/*.xml")

    # Split IDs index the flattened XML objects in filename order, starting at zero.
    split_ids = {}
    for split in ("train", "val", "test"):
        lines = (args.src_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        split_ids[split] = [int(line) for line in lines if line.strip()]
    ids = [i for split in split_ids.values() for i in split]
    if sorted(ids) != list(range(len(records))):
        parser.error(f"Split IDs must cover each object from 0 to {len(records) - 1} exactly once")
    splits = {name: [records[i] for i in indices] for name, indices in split_ids.items()}
    splits["all"] = records
    write_splits(args.out_dir, "rsvg", splits)


if __name__ == "__main__":
    main()
