"""Official format, call of the official scorer and a fast cF1 for the bootstrap."""
from __future__ import annotations

import ast
import math
import numbers
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from .data import KEY_FIELDS, LIST_KEY, write_jsonl

D_MAX = math.sqrt(128)
# The script only prints these errors to stdout, skips the line or pair and still reports cF1.
SCRIPT_ERRORS = ("An unknown error occurred", "JSON parsing error", "Failed to parse VA")


def clip_va(preds: dict[str, list[tuple]]) -> dict[str, list[tuple]]:
    """Clip V and A to [1, 9]: the scorer gives 0 outside the range. The input predictions are not modified.

    NaN and infinity are errors, not range violations.
    """
    def clip(sid, x):
        if not math.isfinite(x):
            raise ValueError(f"{sid}: V or A is not finite: {x!r}")
        return min(9.0, max(1.0, x))
    return {sid: [t[:-2] + (clip(sid, t[-2]), clip(sid, t[-1])) for t in ts] for sid, ts in preds.items()}


def to_records(preds: dict[str, list[tuple]], subtask: int) -> list[dict]:
    """Predictions in the official format, VA as "%.2f#%.2f".

    ValueError, if text fields are not strings or V and A are not finite numbers. The range is not clipped.
    """
    fields = KEY_FIELDS[subtask]
    records = []
    for sid, tuples in preds.items():
        items = []
        for t in tuples:
            if len(t) != len(fields) + 2:
                raise ValueError(f"{sid}: tuple of length {len(t)} does not fit subtask {subtask}")
            if not all(isinstance(x, str) for x in t[:-2]):
                raise ValueError(f"{sid}: text fields must be strings: {t!r}")
            if not all(isinstance(x, numbers.Real) and math.isfinite(x) for x in t[-2:]):
                raise ValueError(f"{sid}: V and A must be finite numbers: {t!r}")
            items.append({**dict(zip(fields, t)), "VA": "%.2f#%.2f" % t[-2:]})
        records.append({"ID": sid, LIST_KEY[subtask]: items})
    return records


def score(pred_records: list[dict], gold_records: list[dict], subtask: int, eval_script_path) -> dict:
    """cF1 and the other numbers of the official script (fractions, not percent), without --do_norm.

    The script needs scipy in the same environment. TP in the result is continuous (sum of VA qualities).
    """
    if subtask not in KEY_FIELDS:
        raise ValueError("score supports subtasks 2 and 3")
    script = Path(eval_script_path).resolve()
    if not script.is_file():
        raise FileNotFoundError(script)
    with tempfile.TemporaryDirectory() as tmp:
        pred_path, gold_path = Path(tmp) / "pred.jsonl", Path(tmp) / "gold.jsonl"
        write_jsonl(pred_path, pred_records)
        write_jsonl(gold_path, gold_records)
        cmd = [sys.executable, "-I", "-X", "utf8", str(script),
               "-t", str(subtask), "-p", str(pred_path), "-g", str(gold_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    marker = "Final Results: "
    if proc.returncode != 0 or marker not in proc.stdout or any(e in proc.stdout for e in SCRIPT_ERRORS):
        raise RuntimeError(f"The scorer failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return ast.literal_eval(proc.stdout.rsplit(marker, 1)[1].strip())


def _key(t: tuple) -> tuple:
    return tuple(x.lower() for x in t[:-2])


def matched_pairs(pred: list[tuple], gold: list[tuple]) -> list[tuple[tuple, tuple]]:
    """Pairs (pred, gold) of one sentence according to the rules of the scorer.

    Keys are case-insensitive; a key predicted twice does not match.
    """
    by_key = defaultdict(list)
    for p in pred:
        by_key[_key(p)].append(p)
    out = []
    for g in gold:
        candidates = by_key.get(_key(g), ())
        if len(candidates) == 1:
            out.append((candidates[0], g))
    return out


def va_quality(pred: tuple, gold: tuple) -> float:
    """1 − VA distance / sqrt(128); the prediction is rounded to two decimals, as in a submission."""
    # Not round(): for numpy numbers it rounds differently from "%.2f" in to_records.
    v, a = float("%.2f" % pred[-2]), float("%.2f" % pred[-1])
    if not (1.0 <= v <= 9.0 and 1.0 <= a <= 9.0):
        return 0.0
    return max(0.0, 1.0 - math.sqrt((v - gold[-2]) ** 2 + (a - gold[-1]) ** 2) / D_MAX)


def sentence_counts(pred: list[tuple], gold: list[tuple]) -> tuple[float, int, int]:
    """(continuous TP, number of predictions, number of gold tuples) of one sentence."""
    return sum(va_quality(p, g) for p, g in matched_pairs(pred, gold)), len(pred), len(gold)


def fast_cf1(preds: dict[str, list[tuple]], gold: dict[str, list[tuple]]) -> float:
    """cF1 = 2·cTP / (number of predictions + number of gold tuples); equal to the official script."""
    tp = n_pred = n_gold = 0
    for sid in gold.keys() | preds.keys():
        c = sentence_counts(preds.get(sid, []), gold.get(sid, []))
        tp, n_pred, n_gold = tp + c[0], n_pred + c[1], n_gold + c[2]
    return 2 * tp / (n_pred + n_gold) if tp else 0.0
