"""Algorithm 1. Fix decisions on a complete query group before scoring any loss."""
from collections import Counter

import torch

from georod.callbacks.teacher_refresh import TeacherRefreshCallback
from georod.loss.grpo import log_probs
from georod.loss.joint import routed_loss
from georod.loss.place_value import token_weights
from georod.model import decode, encode, open_image, pieces, response_logits
from georod.rewards import route
from georod.rollout import sample_group, sample_snapshot
from georod.template.privileged import teacher_image


def _teacher_prompt(image, row, processor, cfg, inputs, device):
    enhanced = teacher_image(image, row["bbox_2d"], cfg)
    guided = encode(processor, enhanced, row["query"], device)
    if not torch.equal(inputs["input_ids"], guided["input_ids"]):
        raise ValueError("The spatial cue must preserve the tokenized prompt")
    return guided


def _score(student, teacher, reference, processor, inputs, frozen_inputs, guided,
           ids, decision, n_rl, cfg):
    """Score the student prefix on all required policies without a second rollout."""
    aux_ids = ids.to(frozen_inputs["input_ids"].device)
    teacher_logits = weights = None
    with torch.no_grad():
        ref_logits = response_logits(reference, frozen_inputs, aux_ids)
        ref = log_probs(ref_logits, aux_ids).to(ids.device)
        del ref_logits
        if decision.vpd:
            teacher_logits = response_logits(teacher, guided, aux_ids).to(ids.device)
    if decision.vpd:
        weights = token_weights(pieces(processor, ids), cfg)
    logits = response_logits(student, inputs, ids)
    return routed_loss(logits, ids, ref, teacher_logits, weights, decision, n_rl, cfg)


def query_update(student, teacher, reference, processor, row, cfg, stats,
                 scale=1.0, sampled_ids=None, *, backward=torch.autograd.backward, trace=None):
    """One complete query, backpropagating one response at a time to bound memory."""
    device = next(student.parameters()).device
    aux = next(reference.parameters()).device
    image = open_image(row)
    inputs = encode(processor, image, row["query"], device)
    ids_list = sample_group(student, inputs, cfg, sampled_ids)
    decisions = route([decode(processor, ids) for ids in ids_list], row["bbox_2d"], cfg)
    n_rl = sum(d.grpo for d in decisions)
    frozen_inputs = {k: v.to(aux) for k, v in inputs.items()}
    guided = None
    if any(d.vpd for d in decisions):
        guided = _teacher_prompt(image, row, processor, cfg, frozen_inputs, aux)

    counts = Counter()
    for index, (ids, d) in enumerate(zip(ids_list, decisions), start=1):
        loss = _score(student, teacher, reference, processor, inputs, frozen_inputs,
                      guided, ids, d, n_rl, cfg)
        if not torch.isfinite(loss.total):
            raise FloatingPointError(f"Non-finite loss for query {row['id']}")
        backward(scale * loss.total)
        stats.add(d, loss.anchor, loss.kd)
        counts.update(loss.terms)
        counts["loss"] += loss.total.item()
        counts[d.label] += 1
        counts["grpo_count"] += int(d.grpo)
        counts["vpd_count"] += int(d.vpd)
        if trace is not None:
            trace.append(dict(query_id=row["id"], index=index, tokens=len(ids),
                              box=d.box, iou=d.iou, reward=d.reward, advantage=d.advantage,
                              label=d.label, grpo=d.grpo, vpd=d.vpd,
                              rl_denominator=n_rl, kd=loss.kd, anchor=loss.anchor,
                              response_loss=loss.total.item()))
        del loss
    return counts


class GeoRoDTrainer:
    """The Swift driver commits one student update after all complete query groups."""

    def __init__(self, roles, args, cfg):
        if roles.reference is None or roles.teacher is None:
            raise ValueError("GeoRoD needs the teacher and frozen SFT reference")
        self.roles, self.args, self.cfg = roles, args, cfg
        self.refresh = TeacherRefreshCallback(cfg, roles.teacher)

    def accumulate(self, batch, step, backward, stats, trace):
        roles, cfg, args = self.roles, self.cfg, self.args
        groups = [None] * len(batch)
        if args.backend == "vllm":
            groups = sample_snapshot(roles.student, roles.processor, batch, cfg, step,
                                     args.vllm_python, args.vllm_devices)
        totals = Counter()
        # The sampler sees one policy snapshot. Accumulate in query-aligned
        # chunks (7 groups each at the main budget), never split the G responses.
        from georod.dataset.batches import microbatches
        for part in microbatches(len(batch), cfg.accumulation):
            for i in part:
                totals.update(query_update(
                    roles.student, roles.teacher, roles.reference, roles.processor, batch[i],
                    cfg, stats, scale=1/len(batch), sampled_ids=groups[i],
                    backward=backward, trace=trace))
            totals["accumulations"] += 1
        if stats.count != len(batch) * cfg.group_size:
            raise RuntimeError("An update must contain exactly G responses per query")
        return totals
