"""Shared geometry and Swift records adapted from the QRPO data converters."""

import argparse
import json
import math
from pathlib import Path


def converter_parser(description, offset):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--src-dir", "--src_dir", type=Path, required=True)
    parser.add_argument("--image-prefix", "--image_prefix", type=Path, required=True,
                        help="Local directory containing the source images.")
    parser.add_argument("--out-dir", "--out_dir", type=Path, required=True)
    parser.add_argument("--sample-id-offset", "--sample_id_offset", type=int, default=offset)
    return parser


def image_path(prefix, name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a relative image filename")
    root = prefix.resolve()
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root):
        raise ValueError(f"Image outside --image-prefix: {name!r}")
    return path


def clip_xyxy(bbox, size, *, truncate=False):
    """Use the dataset's pixel rounding rule. Reject boxes with no visible area."""
    if len(size) != 2 or any(type(d) is not int or d <= 0 for d in size):
        raise ValueError(f"Invalid image dimensions: {size!r}")
    if (not isinstance(bbox, (list, tuple)) or len(bbox) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in bbox)):
        raise ValueError(f"Invalid xyxy coordinates: {bbox!r}")
    x1, y1, x2, y2 = map(int if truncate else round, bbox)
    width, height = size
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def make_record(path, size, bbox, expression, sample_id, metadata):
    if not path.is_file():
        raise FileNotFoundError(path)
    if bbox is None:
        raise ValueError(f"No visible box for {path}, sample {sample_id}")
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError(f"Empty expression for sample {sample_id}")
    norm = [v * 1000 // size[i % 2] for i, v in enumerate(bbox)]
    if norm[0] >= norm[2] or norm[1] >= norm[3]:
        raise ValueError(f"Box collapses after normalization for {path}, sample {sample_id}")
    return {
        "solution": {
            "name": "rs_grounding",
            "arguments": {"action": "locate", "coordinate": bbox},
        },
        "images": str(path),
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": (
                f"Locate {expression.strip()}, output its bbox coordinates using JSON format."
            )},
            {"role": "assistant", "content": json.dumps({"bbox_2d": norm}, separators=(",", ": "))},
        ],
        "additional_paras": json.dumps(
            {"image_size": size, "ui_type": "object", **metadata}, ensure_ascii=False, allow_nan=False
        ),
        "sample_id": sample_id,
    }


def write_splits(out_dir, prefix, splits, stats=None):
    seen = {}
    for split, records in splits.items():
        if split == "all":  # Optional concatenated export
            continue
        for record in records:
            expression = " ".join(record["messages"][1]["content"].split()).casefold()
            key = (record["images"], expression, tuple(record["solution"]["arguments"]["coordinate"]))
            previous = seen.setdefault(key, split)
            if previous != split:
                raise ValueError(f"Duplicate example across splits {previous} and {split}, "
                                 f"sample {record['sample_id']}. Check the source annotations.")
    paths = {name: out_dir / f"{prefix}_{name}.jsonl" for name in splits}
    stats_path = out_dir / "convert_stats.json"
    outputs = list(paths.values())
    if stats is not None:
        outputs.append(stats_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in outputs:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {path}. Choose another --out-dir.")
    for name, path in paths.items():
        records = splits[name]
        with path.open("x", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        print(f"Wrote {path} ({len(records)} records)")
    if stats is not None:
        with stats_path.open("x", encoding="utf-8") as stream:
            json.dump(stats, stream, ensure_ascii=False, indent=2)
        print(f"Wrote {stats_path}")
