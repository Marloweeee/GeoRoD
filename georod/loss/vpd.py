"""Visual-privileged distillation (Eqs. 9–12)."""
import torch.nn.functional as F


def vpd(student, teacher, weights):
    """Eqs. 9–12. Return the weighted loss AND the unweighted safety statistic."""
    if student.shape != teacher.shape or len(student) != len(weights) or not weights:
        raise ValueError("Expected aligned next-token distributions and one weight per token")
    log_s = F.log_softmax(student.float(), dim=-1)
    log_t = F.log_softmax(teacher.detach().float(), dim=-1)
    kl = (log_s.exp() * (log_s - log_t)).sum(-1)
    return (kl * kl.new_tensor(weights)).mean(), kl.detach().mean()
