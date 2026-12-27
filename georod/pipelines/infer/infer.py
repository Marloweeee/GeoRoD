"""Keep target-aware scoring and diagnostics outside the student engine."""
import json
from pathlib import Path

from georod.data import load_records
from georod.infer_engine import InferRequest, load_requests
from georod.metrics import response_iou
from georod.rewards import parse_box


class GroundingPipeline:
    def __init__(self, engine, samples=0, teacher_probe=False):
        self.engine = engine
        self.samples = samples
        self.teacher_probe = teacher_probe

    def stream(self, requests, targets=None):
        """Yield raw predictions and separate timing records in input order."""
        if self.teacher_probe and (not self.samples or targets is None):
            raise ValueError("Teacher probes need independent samples and annotated targets")
        for request in requests:
            output = self.engine.infer(request, self.samples)
            prediction = output.prediction()
            timing = {"kind": "greedy", "id": request.id, "seconds": output.seconds}
            if targets is not None:
                target = targets[request.id]
                timing["iou"] = response_iou(output.greedy, target)
                if self.teacher_probe:
                    prediction["teacher"] = self.engine.teacher_probe(request, target)
            yield prediction, timing

    def write(self, out, requests, targets, metadata):
        """Write logs without embedding targets, images or local checkpoint paths."""
        out = Path(out)
        out.mkdir(parents=True)
        (out/"run.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
        with (out/"predictions.jsonl").open("x", encoding="utf-8") as results, \
             (out/"greedy.jsonl").open("x", encoding="utf-8") as times:
            for prediction, timing in self.stream(requests, targets):
                results.write(json.dumps(prediction, ensure_ascii=False)+"\n")
                times.write(json.dumps(timing)+"\n")


def run(args, cfg):
    """Resolve requests first so malformed inputs fail before model loading."""
    import torch
    from georod.infer_engine.engine import GroundingEngine

    targets = None
    if args.data is not None:
        rows = load_records(args.data)
        from georod.protocol import check_split
        check_split(rows, args.benchmark, "test")
        targets = {r["id"]: r["bbox_2d"] for r in rows}
        requests = [InferRequest.from_record(r) for r in rows]
    elif args.queries is not None:
        requests = load_requests(args.queries)
    else:
        requests = [InferRequest("single", str(args.image), args.query)]

    torch.manual_seed(cfg.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    engine = GroundingEngine.from_checkpoint(args.model, cfg, device, args.dtype)
    if args.image is not None:
        raw = engine.infer(requests[0]).greedy
        print(json.dumps({"bbox_2d": parse_box(raw), "raw": raw}, ensure_ascii=False))
        return

    metadata = dict(benchmark=args.benchmark if args.data else None, config=vars(cfg), model_class=type(engine.model).__name__, loader="ms-swift",
                    dtype=args.dtype, samples=args.samples, teacher_probe=args.teacher_probe,
                    queries=len(requests), torch=torch.__version__)
    GroundingPipeline(engine, args.samples, args.teacher_probe).write(
        args.out, requests, targets, metadata)
