"""Check image–expression pair counts against Section IV-A of GeoRoD V1.7."""
import argparse
import json
from pathlib import Path


BENCHMARKS = ("rrsisd", "dior", "avvg", "custom")
SPLITS = ("train", "val", "test")
EXPECTED_QUERIES = {
    ("rrsisd", "train"): 12181,
    ("rrsisd", "val"): 1740,
    ("rrsisd", "test"): 3481,
    ("dior", "test"): 7500,
    ("avvg", "test"): 6139,
}


def check_split(rows, benchmark, split):
    """Check a decoded split before shuffling, slicing or dropping a partial batch."""
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark {benchmark!r}, choose one of {BENCHMARKS}")
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}, choose one of {SPLITS}")
    expected = EXPECTED_QUERIES.get((benchmark, split))
    actual = len(rows)
    if expected is not None and actual != expected:
        raise ValueError(
            f"{benchmark}/{split}: expected {expected} image-expression pairs "
            f"under V1.7, found {actual}. Check the source split and conversion."
        )
    return {
        "benchmark": benchmark,
        "split": split,
        "queries": actual,
        "expected_queries": expected,
        "count_checked": expected is not None,
    }


def main(argv=None):
    from .dataset.grounding import load_records

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Canonical annotated JSONL")
    parser.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    parser.add_argument("--split", required=True, choices=SPLITS)
    args = parser.parse_args(argv)
    try:
        report = check_split(load_records(args.data), args.benchmark, args.split)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
