"""One source of GeoRoD hyperparameters for the V1.7 training and evaluation paths."""
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "configs" / "v1.7.json"


def load():
    cfg = SimpleNamespace(**json.loads(BASE.read_text(encoding="utf-8")))
    if (cfg.group_size != 8 or cfg.queries_per_update != 14 or cfg.accumulation != 2
            or cfg.batch_size != 4 or cfg.weighting != "place_value" or cfg.cue != "gaussian"
            or not 0 <= cfg.tau_f < cfg.tau_g <= 1 or cfg.epsilon <= 0):
        raise ValueError("Inconsistent V1.7 budget or supervision settings")
    return cfg


def check_swift():
    """Fail early if another package shadows the bundled research branch."""
    import swift
    actual = Path(swift.__file__).resolve().parent
    if actual != (ROOT / "swift").resolve():
        raise RuntimeError(f"Loaded a different Swift package from {actual}. "
                           "Start python -m georod from the repository root.")
    return swift.__version__
