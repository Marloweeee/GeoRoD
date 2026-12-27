"""Prepare multimodal prompts and align the response prefix for scoring."""
import json
import torch
from PIL import Image
from ..dataset.grounding import PREFIX, SUFFIX


def open_image(record):
    with Image.open(record["image"]) as img:
        if "image_size" in record and tuple(record["image_size"]) != img.size:
            raise ValueError("image_size disagrees with decoded image dimensions")
        return img.convert("RGB")


def prompt(processor, query):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": PREFIX + query + SUFFIX},
        ]},
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(processor, image, query, device):
    result = processor(text=[prompt(processor, query)], images=[image], return_tensors="pt")
    return {k: result[k].to(device) for k in
            ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}


def targets(processor, box, device):
    tok = processor.tokenizer
    text = json.dumps({"bbox_2d": box}, separators=(",", ": "))
    ids = tok.encode(text, add_special_tokens=False)
    if tok.eos_token_id is None:
        raise ValueError("Response termination requires an EOS id")
    return torch.tensor(ids + [tok.eos_token_id], device=device)


def decode(processor, ids):
    return processor.tokenizer.decode(ids.tolist(), skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)


def pieces(processor, ids):
    # Keep a position for EOS even though it is not emitted in the JSON.
    return [processor.tokenizer.decode([t], skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
            for t in ids.tolist()]


def response_logits(model, inputs, ids):
    """Index the logit immediately BEFORE each response token, including EOS."""
    if ids.ndim != 1 or ids.numel() == 0:
        raise ValueError("An unpadded response needs at least one token")
    x = dict(inputs)
    x["input_ids"] = torch.cat((x["input_ids"], ids[None]), 1)
    x["attention_mask"] = torch.cat((x["attention_mask"], torch.ones_like(ids[None])), 1)
    logits = model(**x, use_cache=False, logits_to_keep=len(ids)+1).logits
    return logits[0, -len(ids)-1:-1]
