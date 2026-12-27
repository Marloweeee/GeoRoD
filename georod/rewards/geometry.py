"""V1.7 Eqs. (3)–(4). Geometry and reward for one predicted box."""
import json
import re
from dataclasses import dataclass
from typing import Optional, Tuple

Box = Tuple[float, float, float, float]


def valid(box):
    return (isinstance(box, (tuple, list)) and len(box) == 4
            and all(type(x) in (int, float) and 0 <= x <= 1000 for x in box)
            and box[0] < box[2] and box[1] < box[3])


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field in response")
    return obj


def parse_box(text: str) -> Optional[Box]:
    """Accept one JSON prediction, optionally fenced or in a singleton list."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = re.sub(r"^json\s*", "", text[3:-3].strip(), flags=re.I)
    try:
        obj = json.loads(text, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return None
    if isinstance(obj, list) and len(obj) == 1:
        obj = obj[0]
    box = obj.get("bbox_2d") if isinstance(obj, dict) else None
    return tuple(box) if valid(box) else None


def overlap(a, b):
    """Continuous xyxy edges. Both inputs must already be valid."""
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, dx) * max(0, dy)
    union = sum((r-l)*(d-t) for l, t, r, d in (a, b)) - inter
    enc = (max(a[2], b[2])-min(a[0], b[0])) * (max(a[3], b[3])-min(a[1], b[1]))
    return inter / union, inter / union - (enc - union) / enc


def iou(a, b):
    return overlap(a, b)[0]


@dataclass(frozen=True)
class GeometricScore:
    """An invalid prediction has zero evaluation IoU and receives the penalty."""
    box: Optional[Box]
    iou: float
    reward: float


def score_response(response: str, target: Box, cfg) -> GeometricScore:
    """Evaluate the gates before computing overlap. Never penalize bad annotations."""
    if not valid(target):
        raise ValueError("Expected a valid target")
    box = parse_box(response)
    if box is None:
        return GeometricScore(None, 0.0, -cfg.kappa)
    u, g = overlap(box, target)
    reward = cfg.alpha*u + cfg.beta*g + cfg.gamma*(u >= cfg.tau_hit)
    return GeometricScore(box, u, reward)
