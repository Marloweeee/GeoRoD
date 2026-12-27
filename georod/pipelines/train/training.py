"""Build the query budget and run a local Swift SFT or GeoRoD stage."""
import argparse
import json
import os
from pathlib import Path
import random

from ...config import check_swift, load
from ...dataset.grounding import load_records
from ...protocol import BENCHMARKS, check_split


def schedule(n, stage, cfg, queries_per_step=None, max_steps=None):
    # At G=8, 14 complete query groups per update give 870 RRSIS-D steps.
    size = queries_per_step if queries_per_step is not None else (
        cfg.batch_size * cfg.accumulation if stage == "sft" else cfg.queries_per_update)
    if size <= 0 or n < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("Query and step counts must be positive")
    if stage == "sft" and size > cfg.batch_size * cfg.accumulation:
        raise ValueError(f"SFT supports at most {cfg.batch_size * cfg.accumulation} queries per update")
    count = (n + size - 1) // size if stage == "sft" else n // size
    if count == 0:
        raise ValueError("A complete optimizer batch is required for RLHF")
    return size, min(count, max_steps) if max_steps else count


def run(stage, argv):
    p = argparse.ArgumentParser(prog=f"python -m georod {stage}", description=__doc__)
    p.add_argument("--model", type=Path, help="Base (SFT) or SFT (RLHF) model directory")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--benchmark", choices=BENCHMARKS, default="rrsisd")
    p.add_argument("--out", type=Path, help="New local output directory")
    p.add_argument("--device", help="CPU or the primary visible CUDA device")
    p.add_argument("--plan", action="store_true", help="Inspect data and schedule without model imports")
    p.add_argument("--queries-per-step", type=int, help="Custom split only")
    p.add_argument("--max-steps", type=int, help="Custom split only")
    p.set_defaults(stage=stage, trace_rollouts=False, aux_device=None, backend=None)
    if stage == "rlhf":
        p.add_argument("--aux-device", help="Device for teacher and frozen reference")
        p.add_argument("--backend", choices=("vllm", "hf"), default="vllm")
        p.add_argument("--vllm-python", help="Interpreter for an isolated vLLM environment")
        p.add_argument("--vllm-devices", help="Dedicated physical CUDA indices")
        p.add_argument("--trace-rollouts", action="store_true", help="Log parsed predictions and decisions")
    args = p.parse_args(argv)
    if stage == "rlhf" and not args.plan:
        from ...rewards import routing
        if getattr(routing, "RELEASE_NOTICE", None):
            p.error(routing.RELEASE_NOTICE)
    if args.benchmark != "custom" and (args.max_steps is not None or args.queries_per_step is not None):
        p.error("Use --benchmark custom for abbreviated schedules")
    cfg = load()
    rows = load_records(args.data)
    try:
        report = check_split(rows, args.benchmark, "train")
        size, steps = schedule(len(rows), stage, cfg, args.queries_per_step, args.max_steps)
    except ValueError as exc:
        p.error(str(exc))
    lr = cfg.sft_lr if stage == "sft" else cfg.lr
    used = min(steps * size, len(rows))
    report.update(stage=stage, config=vars(cfg), backend=args.backend, queries_per_step=size,
                  steps=steps, queries_used=used, dropped_queries=len(rows)-used,
                  learning_rate=lr, trace_rollouts=args.trace_rollouts)
    if args.plan:
        print(json.dumps(report, indent=2))
        return
    if not args.model or not args.out or args.out.exists() or args.out.is_symlink():
        p.error("Supply a trusted --model and a new --out directory")
    if args.backend == "vllm" and not (args.vllm_devices and args.vllm_python):
        p.error("Supply --vllm-devices and --vllm-python for vLLM, or --backend hf for local sampling")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        p.error("Use one student process. Distributed optimizer state is not implemented.")
    report["swift"] = check_swift()
    import torch
    from swift.trainers.georod import run as optimize
    from ...callbacks.step_log import StepRecorder
    from ...model import save
    from .rlhf import prepare_roles

    torch.manual_seed(cfg.seed)
    random.Random(cfg.seed).shuffle(rows)
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    roles = prepare_roles(args, cfg)
    if stage == "sft":
        from ...trainers.sft_trainer import SFTTrainer
        method = SFTTrainer(roles, args, cfg)
    else:
        from swift.rlhf_trainers.georod_trainer import GeoRoDTrainer
        method = GeoRoDTrainer(roles, args, cfg)
    args.out.mkdir(parents=True)
    report.update(model_class=type(roles.student).__name__, torch=str(torch.__version__))
    (args.out/"run.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    with StepRecorder(method, args) as recorder:
        optimize(recorder, rows, cfg, lr, size, steps)
        if recorder.completed != steps:
            raise RuntimeError("Incomplete training run. No checkpoint exported.")
    save(roles.student, roles.processor, args.out/"student")
