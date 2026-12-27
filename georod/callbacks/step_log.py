"""Record completed optimizer steps and optional trajectory diagnostics."""
from contextlib import ExitStack
import json
import time

import torch

from .teacher_refresh import Stats
from ..model import synchronize


class StepRecorder:
    """Keep the decision log separate from the teacher refresh lifecycle."""

    def __init__(self, method, args):
        self.method = method
        self.device = next(method.roles.student.parameters()).device
        self.aux = self.device
        if method.roles.reference is not None:
            self.aux = next(method.roles.reference.parameters()).device
        self.args = args
        self.pending = None
        self.completed = 0

    def __enter__(self):
        self.files = ExitStack()
        try:
            self.log = self.files.enter_context((self.args.out/"train.jsonl").open("x", encoding="utf-8"))
            self.details = None
            if self.args.trace_rollouts:
                self.details = self.files.enter_context(
                    (self.args.out/"rollouts.jsonl").open("x", encoding="utf-8"))
        except BaseException:
            self.files.close()
            raise
        return self

    def __exit__(self, *exc):
        self.files.close()
        if exc[0] is None and self.pending is not None:
            raise RuntimeError("Uncommitted training step")

    def backward_step(self, batch, step, backward):
        """Stage metrics only. Teacher synchronization waits for optimizer.step()."""
        if self.pending is not None or step != self.completed + 1 or not batch:
            raise RuntimeError("Invalid training step sequence or empty batch")
        self.method.roles.student.eval()
        for device in {self.device, self.aux}:
            synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
        self.started = time.perf_counter()
        observations = Stats()
        details = [] if self.details is not None else None
        totals = self.method.accumulate(batch, step, backward, observations, details)
        self.pending = (step, len(batch), totals, observations, details)
        return totals["loss"]/len(batch)

    def finish(self, step):
        if self.pending is None or self.pending[0] != step:
            raise RuntimeError("A completed optimizer update needs exactly one staged batch")
        _, n, totals, observations, details = self.pending
        status = {}
        if self.method.refresh is not None:
            status = self.method.refresh.on_optimizer_step(step, self.method.roles.student, observations)
            status["kd_count"] = observations.kd_count
            for field in ("good", "ambiguous", "failed"):
                status[field] = totals[field]
        devices = {self.device, self.aux}
        for device in devices:
            synchronize(device)
        elapsed = time.perf_counter()-self.started
        peaks = {str(d): torch.cuda.max_memory_allocated(d) for d in devices if d.type == "cuda"}
        record = dict(kind="train", step=step, seconds=elapsed, queries=n,
                      peak_bytes=peaks.get(str(self.device)), device_peaks=peaks)
        record.update(status)
        record.update({k: v/n if k.endswith("loss") else v for k, v in totals.items()})
        if details is not None:
            for item in details:
                print(json.dumps(dict(step=step, **item), allow_nan=False), file=self.details)
            self.details.flush()
        print(json.dumps(record, allow_nan=False), file=self.log, flush=True)
        self.completed = step
        self.pending = None
        return record
