"""Public interfaces for GeoRoD's geometry-aware rollout routing."""
from dataclasses import dataclass
from typing import Optional

from .geometry import Box


RELEASE_NOTICE = (
    "The implementations of route and classify will be released after paper acceptance. "
    "GeoRoD post-training requires both functions. Use --plan to inspect the training budget."
)


@dataclass(frozen=True)
class Decision:
    box: Optional[Box]
    iou: float
    reward: float
    advantage: float
    label: str
    grpo: bool
    vpd: bool


def classify(is_valid, score, advantage, cfg):
    """Return a rollout's quality label. Implementation pending paper acceptance."""
    raise NotImplementedError(RELEASE_NOTICE)


def route(responses, target, cfg):
    """Return one Decision per response. Implementation pending paper acceptance."""
    raise NotImplementedError(RELEASE_NOTICE)
