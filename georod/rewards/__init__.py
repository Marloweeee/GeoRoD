"""Dependency-free geometry and routing shared by training and analysis."""
from .geometry import Box, GeometricScore, iou, overlap, parse_box, score_response, valid
from .routing import Decision, classify, route

__all__ = [
    "Box", "GeometricScore", "Decision", "valid", "parse_box", "overlap", "iou",
    "score_response", "classify", "route",
]
