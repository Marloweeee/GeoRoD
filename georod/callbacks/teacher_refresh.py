"""Equation 16. One observation per completed optimizer step."""
from collections import deque
from dataclasses import dataclass
import math


@dataclass
class Stats:
    count: int = 0
    iou_sum: float = 0.0
    failed: int = 0
    kd_sum: float = 0.0
    kd_count: int = 0
    anchor_sum: float = 0.0

    def add(self, decision, anchor, kd):
        self.count += 1
        self.iou_sum += decision.iou
        self.failed += int(decision.label == "failed")
        self.anchor_sum += anchor
        if kd is not None and decision.label == "failed":
            self.kd_sum += kd
            self.kd_count += 1


def _le(x, y):
    # Resist last-bit summation errors exactly at the inclusive Eq. 16 gates.
    return x <= y or math.isclose(x, y, rel_tol=0, abs_tol=1e-12)


class Refresh:
    def __init__(self, cfg):
        self.cfg = cfg
        self.window = deque(maxlen=cfg.window)
        self.baseline = None
        self.streak = self.step = 0

    def update(self, stats):
        """Return an action and auditable window statistics. No model mutation here."""
        if stats.count <= 0 or not all(map(math.isfinite, vars(stats).values())):
            raise ValueError("Empty or non-finite monitoring step")
        c = self.cfg
        self.step += 1
        self.window.append(stats)
        n = sum(s.count for s in self.window)
        nk = sum(s.kd_count for s in self.window)
        iou = math.fsum(s.iou_sum for s in self.window)/n
        fail = sum(s.failed for s in self.window)/n
        kd = math.fsum(s.kd_sum for s in self.window)/nk if nk else None
        anchor = math.fsum(s.anchor_sum for s in self.window)/n
        action = "hold"
        gates = {}
        if self.step == c.warmup:
            self.baseline = iou
        elif self.step > c.warmup and (self.step-c.warmup) % c.interval == 0:
            gates = {"progress": _le(self.baseline + c.min_progress, iou),
                     "safety": _le(fail, c.max_failed) and kd is not None and _le(kd, c.max_kd),
                     "anchor": _le(anchor, c.max_anchor)}
            self.streak = self.streak+1 if all(gates.values()) else 0
            if self.streak >= c.consecutive:
                self.baseline, self.streak, action = iou, 0, "copy"
        return {"action": action, "step": self.step, "window_iou": iou, "failed_rate": fail,
                "kd": kd, "anchor": anchor, "baseline": self.baseline, "gates": gates,
                "streak": self.streak}


class TeacherRefreshCallback:
    """Apply Eq. 16 once, after a completed update in the Swift trainer."""

    def __init__(self, cfg, teacher):
        self.monitor = Refresh(cfg)
        self.teacher = teacher

    def on_optimizer_step(self, step, student, observations):
        if self.monitor.step + 1 != step:
            raise RuntimeError("A refresh observation must follow each optimizer step")
        if observations.kd_count != observations.failed:
            raise RuntimeError("Some Eq. 6 failures lack a KD safety observation")
        status = self.monitor.update(observations)
        if status["action"] == "copy":
            self.teacher.load_state_dict(student.state_dict())
        return status
