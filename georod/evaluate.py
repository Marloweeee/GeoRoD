"""Score raw model responses in normalized coordinates. Metrics are percentages."""
import argparse
import json
from .protocol import BENCHMARKS, check_split

from .data import checked_id, load_records, read_rows
from .rewards import iou, parse_box
from .metrics import evaluate, load_predictions
from .metrics.grounding import _groups, _scores, response_iou as _score


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Canonical query JSONL")
    parser.add_argument("--predictions", required=True, help="Model prediction JSONL")
    parser.add_argument("--baseline", help="Baseline prediction JSONL with samples for Table VIII")
    parser.add_argument("--per-query", help="New JSONL file for individual IoUs, hits and baseline groups")
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="rrsisd")
    args = parser.parse_args(argv)
    try:
        rows = load_records(args.data)
        check_split(rows, args.benchmark, "test")
        result = evaluate(args.data, args.predictions, args.baseline, per_query=args.per_query,
                          expected_samples=8)
        result["benchmark"] = args.benchmark
        print(json.dumps(result, indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
