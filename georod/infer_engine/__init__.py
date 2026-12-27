"""The request schema and JSONL reader require only the Python standard library."""
from .protocol import InferRequest, InferResponse, load_requests

__all__ = ["InferRequest", "InferResponse", "load_requests", "GroundingEngine"]


def __getattr__(name):
    if name == "GroundingEngine":
        from .engine import GroundingEngine
        return GroundingEngine
    raise AttributeError(name)
