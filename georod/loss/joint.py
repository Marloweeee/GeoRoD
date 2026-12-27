"""Equation 15. Only one of the two update terms applies to a response."""
from dataclasses import dataclass
from typing import Optional

import torch

from .grpo import drift, grpo, log_probs
from .vpd import vpd


@dataclass
class ResponseLoss:
    total: torch.Tensor
    anchor: float
    kd: Optional[float]
    terms: dict


def routed_loss(logits, ids, reference_logp, teacher_logits, weights, decision, n_rl, cfg):
    if decision.grpo == decision.vpd or decision.vpd != (decision.label == "failed"):
        raise ValueError("A response needs exactly one objective consistent with its quality")
    logp = log_probs(logits, ids)
    anchor = drift(logp.detach(), reference_logp).mean().item()
    if decision.vpd:
        weighted, safety = vpd(logits, teacher_logits, weights)
        return ResponseLoss(cfg.lambda_vpd * weighted, anchor, safety.item(),
                            {"vpd_loss": weighted.item()})
    if n_rl < 1 or teacher_logits is not None:
        raise ValueError("GRPO requires a nonempty RL set and no teacher distribution")
    # All G draws and rescoring share unchanged student parameters. There is
    # exactly one update, so the detached logp represents the old policy here.
    policy = grpo(logp, logp.detach(), reference_logp, decision.advantage, cfg) / n_rl
    return ResponseLoss(policy, anchor, None, {"grpo_loss": policy.item()})
