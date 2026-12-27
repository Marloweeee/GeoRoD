"""Batch-size-one greedy evaluation. Sampling and the privileged probe are opt-in."""
import argparse
import json
from pathlib import Path

from .config import load
from .protocol import BENCHMARKS
from .data import load_records
from .rewards import iou, parse_box
from .pipelines.infer import run

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Annotated split for evaluation")
    source.add_argument("--queries", type=Path, help="Unlabelled JSONL with id, image and query")
    source.add_argument("--image", type=Path, help="One unlabelled local image")
    p.add_argument("--query", help="Expression for --image")
    p.add_argument("--out", type=Path, help="New directory for split predictions")
    p.add_argument("--benchmark", choices=BENCHMARKS, default="rrsisd")
    p.add_argument("--samples", type=int, choices=(0, 8), default=0, help="Optional independent draws for the diagnostic")
    p.add_argument("--teacher-probe", action="store_true", help="Offline diagnostic only (uses GT)")
    p.add_argument("--device", help="Default uses CUDA when available, CPU otherwise")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    args = p.parse_args(argv)
    if args.samples < 0 or args.teacher_probe and not args.samples:
        p.error("Use nonnegative --samples and enable samples for the teacher probe")
    if args.image is not None:
        if not (args.query or "").strip() or args.samples or args.out:
            p.error("--image requires --query and prints only a single greedy result")
    elif args.query is not None or args.out is None:
        p.error("--data and --queries require --out and read the queries from each record")
    if args.queries and args.teacher_probe:
        p.error("--teacher-probe requires an annotated --data split")
    if args.out and args.out.exists():
        p.error("Choose a new output directory")
    try:
        run(args, load())
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
