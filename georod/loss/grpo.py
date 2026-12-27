"""Per-response losses. Call on unpadded [response_length, vocab] logits."""
import torch
import torch.nn.functional as F


def log_probs(logits, ids):
    return F.log_softmax(logits.float(), dim=-1).gather(-1, ids[:, None]).squeeze(-1)


def drift(logp, reference):
    """Non-negative sampled estimator in Eq. 14, with student gradients."""
    diff = reference.detach() - logp
    return diff.expm1() - diff


def grpo(logp, old_logp, reference, advantage, cfg):
    """Eqs. 13–14 for one rollout. The caller averages over RL rollouts only."""
    ratio = (logp-old_logp.detach()).exp()
    clipped = ratio.clamp(1-cfg.clip, 1+cfg.clip)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    return (cfg.beta_kl * drift(logp, reference) - surrogate).mean()
