"""One response group per query. Loading this module does not import torch."""
from .protocol import validate_group


def vocabulary_size(model):
    """A supplied token must fit both the input embedding and output head."""
    sizes = []
    for name in ("get_input_embeddings", "get_output_embeddings"):
        getter = getattr(model, name, None)
        layer = getter() if getter is not None else None
        if layer is not None:
            sizes.append(layer.weight.shape[0])
    if not sizes:
        config = getattr(model, "config", None)
        text = getattr(config, "text_config", config)
        size = getattr(text, "vocab_size", None)
        if type(size) is not int or size <= 0:
            raise ValueError("Cannot determine the student vocabulary size")
        sizes.append(size)
    return min(sizes)


def sample_group(student, inputs, cfg, sampled_ids=None):
    """Return G unpadded 1-D long tensors, one per sampled response.

    The HF path uses G sequential draws to retain the original RNG order.
    Supplied groups use the same IDs for routing and causal rescoring.
    """
    import torch
    device = inputs["input_ids"].device
    if sampled_ids is None:
        from ..model import generate
        result = [generate(student, inputs, cfg, True) for _ in range(cfg.group_size)]
        for ids in result:
            if ids.ndim != 1 or not 1 <= ids.numel() <= cfg.max_new_tokens:
                raise ValueError("Invalid generated response length or shape")
        return [ids.to(device=device, dtype=torch.long) for ids in result]

    if isinstance(sampled_ids, torch.Tensor):
        sampled_ids = sampled_ids.tolist()
    if isinstance(sampled_ids, (tuple, list)):
        sampled_ids = [ids.tolist() if isinstance(ids, torch.Tensor) else ids for ids in sampled_ids]
    validate_group(sampled_ids, cfg, vocabulary_size(student))
    return [torch.tensor(ids, device=device, dtype=torch.long) for ids in sampled_ids]
