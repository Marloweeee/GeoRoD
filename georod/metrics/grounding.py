"""Score raw model responses in normalized coordinates. Metrics are percentages."""
from pathlib import Path
import json
from statistics import fmean

from georod.data import checked_id, load_records, read_rows
from georod.rewards import iou, parse_box


def response_iou(response, target):
    box = parse_box(response)
    return 0.0 if box is None else iou(box, target)


def load_predictions(targets, path):
    """Join raw prediction rows to target IDs and infer the common sample budget."""
    rows = {}
    budget = None
    for where, row in read_rows(path):
        key = checked_id(row, rows, where)
        if key not in targets:
            raise ValueError(f"{where}: unknown id {key!r}")
        if not isinstance(row.get("greedy"), str):
            raise ValueError(f"{where}: expected raw greedy text")
        samples = row.get("samples", [])
        if not isinstance(samples, list) or any(not isinstance(s, str) for s in samples):
            raise ValueError(f"{where}: samples must be a list of response strings")
        if budget is not None and len(samples) != budget:
            raise ValueError(f"{where}: inconsistent number of samples")
        budget = len(samples)
        rows[key] = row
    if len(rows) != len(targets):
        missing = sorted(targets.keys() - rows.keys())
        raise ValueError(f"{path}: missing {len(missing)} predictions, including {missing[0]!r}")
    return rows, budget


def _scores(targets, path):
    rows, budget = load_predictions(targets, path)
    greedy, best = {}, {}
    for key, row in rows.items():
        greedy[key] = response_iou(row["greedy"], targets[key])
        if budget:
            best[key] = max(response_iou(s, targets[key]) for s in row["samples"])
    return greedy, best, budget


def _partition(baseline):
    initial, sampled, budget = baseline
    if not budget:
        raise ValueError("baseline requires independent samples for every query")
    return {
        key: ("retention" if initial[key] > 0.5 else "recovery")
             + ("_sample_hit" if sampled[key] > 0.5 else "_sample_miss")
        for key in initial
    }


def _groups(greedy, baseline):
    """Hold the baseline partition fixed and score only the candidate's greedy output."""
    partition = _partition(baseline)
    groups = {}
    recovered = lost = 0
    for hit, name in ((False, "recovery"), (True, "retention")):
        for label in ("sample_hit", "sample_miss"):
            ids = [k for k, group in partition.items() if group == f"{name}_{label}"]
            correct = sum(greedy[k] > 0.5 for k in ids)
            if hit:
                lost += len(ids) - correct
            else:
                recovered += correct
            groups[f"{name}_{label}"] = {
                "queries": len(ids), "correct": correct,
                "Pr@0.5": 100 * correct / len(ids) if ids else None,
            }
    correct = sum(group["correct"] for group in groups.values())
    n = len(partition)
    return {
        "baseline_G": baseline[2], "groups": groups,
        "overall": {"queries": n, "correct": correct, "Pr@0.5": 100 * correct / n},
        "recovered": recovered, "lost": lost, "net_gain": recovered - lost,
    }


def _write_details(path, targets, greedy, best, baseline):
    """Emit Eq. (1) and the two hit events used in Eq. (2) before averaging."""
    partition = _partition(baseline) if baseline is not None else None
    with Path(path).open("x", encoding="utf-8") as stream:
        for key in targets:
            row = {"id": key, "greedy_iou": greedy[key], "greedy_hit": greedy[key] > 0.5}
            if best:
                row.update(best_iou=best[key], delta_iou=best[key]-greedy[key],
                           sample_hit=best[key] > 0.5,
                           delta_hit=int(best[key] > 0.5)-int(row["greedy_hit"]))
            if partition is not None:
                row["baseline_group"] = partition[key]
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def evaluate(data, predictions, baseline=None, *, per_query=None, expected_samples=None):
    """Evaluate one model and optionally compute recovery and retention by baseline group."""
    targets = {r["id"]: r["bbox_2d"] for r in load_records(data)}
    greedy, best, budget = _scores(targets, predictions)
    n = len(targets)
    result = {"queries": n, "mIoU": 100 * fmean(greedy.values())}
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
        result[f"Pr@{threshold}"] = 100 * sum(v > threshold for v in greedy.values()) / n
    if budget:
        passed = sum(v > 0.5 for v in best.values())
        correct = sum(v > 0.5 for v in greedy.values())
        result.update({
            "G": budget, "best_of_G_mIoU": 100 * fmean(best.values()),
            f"Pass@{budget}": 100 * passed / n,
            "gap_iou_pp": 100 * fmean(best[k] - greedy[k] for k in targets),
            "gap_acc_pp": 100 * (passed - correct) / n,
        })
        result["by_threshold"] = {}
        for t in (0.5, 0.6, 0.7, 0.8, 0.9):
            pass_rate = 100 * sum(u > t for u in best.values()) / n
            result["by_threshold"][str(t)] = {
                f"Pass@{budget}": pass_rate,
                "gap_acc_pp": pass_rate - result[f"Pr@{t}"],
            }
    reference = _scores(targets, baseline) if baseline is not None else None
    if expected_samples is not None:
        if budget not in (0, expected_samples):
            raise ValueError(f"Expected greedy alone or {expected_samples} independent samples per query")
        if reference is not None and reference[2] != expected_samples:
            raise ValueError(f"Table VIII requires {expected_samples} independent SFT samples")
    if reference is not None:
        result["table_viii"] = _groups(greedy, reference)
    if per_query is not None:
        _write_details(per_query, targets, greedy, best, reference)
    return result
