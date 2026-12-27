"""Input and output contracts for a single grounding request."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from georod.data import _image, checked_id, read_rows


@dataclass(frozen=True)
class InferRequest:
    """Deliberately omit target boxes, annotations and privileged images."""
    id: str
    image: str
    query: str
    image_size: Optional[Tuple[int, int]] = None

    def __post_init__(self):
        if not isinstance(self.query, str) or not self.query.strip() or "<image>" in self.query:
            raise ValueError("expected a nonempty expression without image placeholders")

    @classmethod
    def from_record(cls, row):
        size = tuple(row["image_size"]) if "image_size" in row else None
        return cls(row["id"], row["image"], row["query"], size)


@dataclass(frozen=True)
class InferResponse:
    id: str
    greedy: str
    seconds: float
    samples: Tuple[str, ...] = ()

    def prediction(self):
        row = {"id": self.id, "greedy": self.greedy}
        if self.samples:
            row["samples"] = list(self.samples)
        return row


def load_requests(path):
    """Validate an entire unlabelled split before creating output or loading weights."""
    root = Path(path).resolve().parent
    requests = {}
    for where, row in read_rows(path):
        if set(row) != {"id", "image", "query"}:
            raise ValueError(f"{where}: unlabelled rows require exactly id, image and query")
        key = checked_id(row, requests, where)
        try:
            image = _image(root, row["image"])
            requests[key] = InferRequest(key, str(image), row["query"])
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc
    return list(requests.values())
