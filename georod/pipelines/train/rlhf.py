"""Distinct student, privileged teacher and fixed SFT reference."""
from dataclasses import dataclass
import copy

import torch

from ...model import load_checkpoint


def frozen_copy(student):
    return copy.deepcopy(student).eval().requires_grad_(False)


@dataclass(frozen=True)
class PolicyModels:
    student: torch.nn.Module
    processor: object
    teacher: object = None
    reference: object = None


def prepare_roles(args, cfg):
    """Only the student is trainable. The teacher and reference do not share storage."""
    device = torch.device(args.device)
    student, processor = load_checkpoint(args.model, device, torch.float32)
    student.requires_grad_(True).eval()
    if args.stage == "sft":
        return PolicyModels(student, processor)
    aux = torch.device(args.aux_device or args.device)
    if aux == device:
        reference = frozen_copy(student)
    else:
        reference, _ = load_checkpoint(args.model, aux, torch.float32)
        reference.requires_grad_(False).eval()
    teacher = frozen_copy(reference)
    return PolicyModels(student, processor, teacher, reference)
