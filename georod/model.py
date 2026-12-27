"""Local Qwen3-VL loading, generation and serialization."""
from pathlib import Path

import torch

from .template.qwen3_vl import decode, encode, open_image, pieces, prompt, response_logits, targets


def load_checkpoint(path, device, dtype):
    path = Path(path).resolve(strict=True)
    if not (path/"config.json").is_file():
        raise ValueError("Supply a local Qwen3-VL checkpoint directory")
    from .config import check_swift
    check_swift()
    from swift.model import get_model_processor
    model, processor = get_model_processor(
        str(path), torch_dtype=dtype, device_map={"": str(device)},
        model_type="qwen3_vl", download_model=False, use_hf=True)
    return model.eval(), processor


@torch.no_grad()
def generate(model, inputs, cfg, sample=False):
    options = dict(max_new_tokens=cfg.max_new_tokens, do_sample=sample,
                   num_beams=1, use_cache=True, return_dict_in_generate=False)
    if sample:
        options.update(temperature=cfg.temperature, top_p=cfg.top_p, top_k=0)
    else:
        options.update(temperature=None, top_p=None, top_k=None)
    ids = model.generate(**inputs, **options)
    return ids[0, inputs["input_ids"].shape[1]:].clone()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save(model, processor, destination):
    model.save_pretrained(destination, safe_serialization=True)
    processor.save_pretrained(destination)
