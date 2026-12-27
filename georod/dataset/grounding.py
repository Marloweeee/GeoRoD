"""Validate normalized grounding records and convert pixel or Swift JSONL."""
import json
from decimal import Decimal
from pathlib import Path, PureWindowsPath

PREFIX = "Locate "
SUFFIX = ", output its bbox coordinates using JSON format."


def read_rows(path):
    """Yield source locations and objects, with an error for empty inputs."""
    found = False
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                item = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{where}: expected a JSON object")
            found = True
            yield where, item
    if not found:
        raise ValueError(f"{path}: no records")


def checked_id(row, seen, where=""):
    prefix = f"{where}: " if where else ""
    key = row.get("id")
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"{prefix}expected a nonempty string id")
    if key in seen:
        raise ValueError(f"{prefix}duplicate id {key!r}")
    return key


def _box(values, size, *, pixels=False):
    kind = "pixel box" if pixels else "bbox_2d"
    types = (int, float) if pixels else (int,)
    if not isinstance(values, list) or len(values) != 4 or any(type(v) not in types for v in values):
        raise ValueError(f"invalid {kind}, expected four {'numbers' if pixels else 'integers'}")
    x1, y1, x2, y2 = values
    if not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
        raise ValueError(f"invalid {kind}, expected in-bounds xyxy with positive area")
    return values


def _check_size(size):
    if not isinstance(size, list) or len(size) != 2 or any(type(d) is not int or d <= 0 for d in size):
        raise ValueError("expected image_size [width, height] with positive integers")


def normalize_box(box, size):
    """Floor each pixel coordinate on the 0..1000 scale, without clipping."""
    _check_size(size)
    _box(box, size, pixels=True)
    scaled = [int(Decimal(str(v)) * 1000 / dim) for v, dim in zip(box, size * 2)]
    return _box(scaled, (1000, 1000))


def _image(root, name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("expected one image path")
    path = PureWindowsPath(name)
    if path.anchor or ".." in path.parts or "\\" in name:
        raise ValueError("image must be a relative path without '..' or backslashes")
    target = (root / name).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f"missing image or path outside the dataset: {name!r}")
    return target


def _swift_pixels(row):
    """Accept both the single-path and the list-of-paths Swift layouts."""
    key = row["sample_id"]
    if type(key) not in (str, int):
        raise ValueError("expected string or integer sample_id")
    image = row["images"]
    if isinstance(image, list):
        if len(image) != 1:
            raise ValueError("expected a single image")
        image = image[0]
    if isinstance(image, dict):
        image = image["path"]
    meta = row["additional_paras"]
    if isinstance(meta, str):
        meta = json.loads(meta)
    users = [msg["content"] for msg in row["messages"] if msg["role"] == "user"]
    if len(users) != 1 or not isinstance(users[0], str):
        raise ValueError("expected a single user message")
    prompt = users[0].strip().removeprefix("<image>").strip()
    if not (prompt.startswith(PREFIX) and prompt.endswith(SUFFIX)):
        raise ValueError("expected a Swift grounding prompt")
    return {
        "id": str(key), "image": image,
        "query": prompt[len(PREFIX):-len(SUFFIX)].strip(),
        "image_size": meta["image_size"], "bbox_xyxy": row["solution"]["arguments"]["coordinate"],
    }


def _load(path, source, image_root=None):
    root = Path(path).resolve().parent
    remapped = {}
    dimensions = {}
    records = {}
    for where, row in read_rows(path):
        try:
            if source == "from-swift":
                row = _swift_pixels(row)
            key = checked_id(row, records)
            query = row.get("query")
            if not isinstance(query, str) or not query.strip() or "<image>" in query:
                raise ValueError("expected a nonempty query without image placeholders")
            if image_root is None:
                image = _image(root, row.get("image"))
            else:
                original = row["image"]
                if not isinstance(original, str) or ".." in PureWindowsPath(original).parts:
                    raise ValueError("invalid Swift image path")
                src = Path(original)
                if src.is_relative_to(image_root):
                    name = src.relative_to(image_root).as_posix()
                else:
                    name = PureWindowsPath(original).name
                image = _image(image_root, name)
                if remapped.setdefault(image, original) != original:
                    raise ValueError("distinct Swift image paths map to the same file")
            row["image"] = str(image)
            if "image_size" in row and image.suffix.lower() in (".png", ".jpg", ".jpeg"):
                _check_size(row["image_size"])
                if image not in dimensions:
                    dimensions[image] = _dimensions(image)
                if row["image_size"] != dimensions[image]:
                    raise ValueError(f"image_size disagrees with file dimensions {dimensions[image]}")
            if source in ("normalize", "from-swift"):
                row["bbox_2d"] = normalize_box(row["bbox_xyxy"], row["image_size"])
            else:
                box = _box(row.get("bbox_2d"), (1000, 1000))
                if "image_size" in row:
                    _check_size(row["image_size"])
                if "bbox_xyxy" in row and normalize_box(row["bbox_xyxy"], row["image_size"]) != box:
                    raise ValueError("pixel and normalized boxes disagree")
            records[key] = row
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise ValueError(f"{where}: {exc}") from exc
    return list(records.values())


def load_records(path) -> list[dict]:
    """Load unique normalized examples, resolving images relative to the split."""
    return _load(path, "canonical")


def _dimensions(path):
    """Read a PNG or JPEG frame size without decoding the entire image."""
    with Path(path).open("rb") as src:
        header = src.read(24)
        if header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR" and len(header) == 24:
            return [int.from_bytes(header[i:i+4], "big") for i in (16, 20)]
        if header[:2] == b"\xff\xd8":
            src.seek(2)
            while src.read(1) == b"\xff":
                marker = src.read(1)
                while marker == b"\xff":
                    marker = src.read(1)
                length = int.from_bytes(src.read(2), "big")
                if length < 2 or marker in (b"\xda", b"\xd9"):
                    break
                if marker and 0xC0 <= marker[0] <= 0xCF and marker[0] not in (0xC4, 0xC8, 0xCC):
                    frame = src.read(5)
                    if len(frame) == 5 and length >= 7:
                        return [int.from_bytes(frame[i:i+2], "big") for i in (3, 1)]
                    break
                src.seek(length - 2, 1)
    raise ValueError(f"provide image_size for this image: {path}")


def _to_swift(row, image):
    size = row["image_size"] if "image_size" in row else _dimensions(row["image"])
    _check_size(size)
    box = row["bbox_2d"]
    pixels = row.get("bbox_xyxy")
    if pixels is None:
        pixels = [v * d / 1000 for v, d in zip(box, size * 2)]
        if normalize_box(pixels, size) != box:
            raise ValueError("cannot reconstruct pixel box")
    return {
        "sample_id": row["id"], "images": [{"path": image}],
        "messages": [
            {"role": "user", "content": f"<image>\n{PREFIX}{row['query']}{SUFFIX}"},
            {"role": "assistant", "content": json.dumps({"bbox_2d": box})},
        ],
        "solution": {"name": "rs_grounding", "arguments": {"action": "locate", "coordinate": pixels}},
        "additional_paras": {"image_size": size},
    }


def convert(source, path, output, image_root=None):
    if source not in ("normalize", "from-swift", "to-swift"):
        raise ValueError("unknown conversion")
    if image_root is not None:
        if source != "from-swift":
            raise ValueError("--image-root applies only to from-swift")
        image_root = Path(image_root).resolve()
    rows = _load(path, source, image_root)
    root = Path(output).resolve().parent
    converted = []
    for row in rows:
        if not Path(row["image"]).is_relative_to(root):
            raise ValueError("output JSONL must be in a parent directory of all images")
        image = Path(row["image"]).relative_to(root).as_posix()
        converted.append(_to_swift(row, image) if source == "to-swift" else dict(row, image=image))
    with Path(output).open("x", encoding="utf-8") as stream:
        for record in converted:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
