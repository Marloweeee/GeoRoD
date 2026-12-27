"""Supervised initialization on normalized coordinate JSON and EOS only."""
from collections import Counter

import torch
from torch.nn import functional as F

from ..dataset.batches import microbatches
from ..model import encode, open_image, response_logits, targets


class SFTTrainer:
    refresh = None

    def __init__(self, roles, args, cfg):
        self.roles, self.cfg = roles, cfg

    def accumulate(self, batch, step, backward, stats, trace):
        processor, student = self.roles.processor, self.roles.student
        device = next(student.parameters()).device
        sums = Counter()
        for part in microbatches(len(batch), self.cfg.accumulation, self.cfg.batch_size):
            for i in part:
                row = batch[i]
                inputs = encode(processor, open_image(row), row["query"], device)
                gold = targets(processor, row["bbox_2d"], device)
                loss = F.cross_entropy(response_logits(student, inputs, gold).float(), gold)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite SFT loss for query {row['id']}")
                backward(loss / len(batch))
                sums["loss"] += loss.item()
            sums["accumulations"] += 1
        return sums
