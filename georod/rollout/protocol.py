"""Validate an entire sampler response before it enters a gradient update."""


def validate_group(samples, cfg, vocab_size):
    """Validate raw response IDs without padding, decoding or changing token order."""
    if not isinstance(samples, (list, tuple)) or len(samples) != cfg.group_size:
        raise ValueError(f"Expected exactly {cfg.group_size} responses per query")
    for index, ids in enumerate(samples):
        if not isinstance(ids, (list, tuple)) or not 1 <= len(ids) <= cfg.max_new_tokens:
            raise ValueError(f"Response {index} must have 1 to {cfg.max_new_tokens} tokens")
        if any(type(token) is not int or not 0 <= token < vocab_size for token in ids):
            raise ValueError(f"Response {index} contains an invalid token ID")


def align_replies(replies, tickets, prompts, cfg, vocab_size):
    """Restore query order and reject stale, duplicate or incomplete groups.

    Text alone cannot identify an image. Tickets are local to a single step.
    Legacy files lacking tickets are unambiguous only with unique prompts.
    """
    if (not isinstance(replies, list) or len(replies) != len(tickets)
            or len(prompts) != len(tickets) or not all(isinstance(r, dict) for r in replies)):
        raise ValueError("Incomplete vLLM batch")
    if any("ticket" in r for r in replies):
        by_ticket = {r["ticket"]: r for r in replies if isinstance(r.get("ticket"), str)}
        if len(by_ticket) != len(tickets) or set(by_ticket) != set(tickets):
            raise ValueError("Mismatched or repeated vLLM query ticket")
        replies = [by_ticket[t] for t in tickets]
    elif len({tuple(p) for p in prompts}) != len(prompts):
        raise ValueError("Duplicate prompts require query tickets")
    groups = []
    for expected, reply in zip(prompts, replies):
        actual = reply.get("prompt_ids")
        if actual != expected or any(type(token) is not int for token in actual):
            raise ValueError("vLLM and training processor disagree on expanded prompt tokens")
        validate_group(reply.get("samples"), cfg, vocab_size)
        groups.append(reply["samples"])
    return groups
