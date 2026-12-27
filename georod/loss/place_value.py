"""Coordinate token alignment (Eq. 11)."""
import re


def token_weights(pieces, cfg):
    """Map character spans back to tokens without counting the '2' in bbox_2d."""
    weights = [cfg.w_nc]*len(pieces)
    text = "".join(pieces)
    fields = list(re.finditer(r'"bbox_2d"\s*:\s*\[([^\]]*)', text))
    if len(fields) != 1:
        return weights
    match = fields[0]
    # For a merged token use the highest covered place once. A decimal
    # point must not change the place values of subsequent coordinates.
    owner = [i for i, piece in enumerate(pieces) for _ in piece]
    start = match.start(1)
    for field in match[1].split(",")[:4]:
        number = re.fullmatch(r"\s*-?([0-9]+)(?:\.([0-9]*))?(?:[eE][+-]?[0-9]+)?\s*", field)
        if number:
            for part in (1, 2):
                for i in range(len(number[part] or "")):
                    token = owner[start+number.start(part)+i]
                    place = len(number[1])-i if part == 1 else 1
                    value = min(cfg.l_max, place)
                    weights[token] = max(weights[token], float(value))
        start += len(field)+1
    return weights
