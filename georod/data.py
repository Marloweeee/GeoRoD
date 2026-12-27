"""Convert local grounding splits between pixel, canonical and Swift formats."""
import argparse

from .dataset.grounding import (
    PREFIX, SUFFIX, _dimensions, _image, _load, checked_id, convert, load_records, normalize_box, read_rows,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("normalize", "from-swift", "to-swift"))
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, help="New file in a parent directory of all images")
    parser.add_argument("--image-root", help="Allow Swift images under this directory, relocating other paths by basename")
    args = parser.parse_args(argv)
    try:
        convert(args.command, args.input, args.output, args.image_root)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
