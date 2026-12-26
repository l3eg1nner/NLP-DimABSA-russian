"""Correction of a constant shift of valence and arousal."""
from __future__ import annotations

import math

import numpy as np

from .bootstrap import review_weights
from .data import records_to_dict, review_id
from .evaluate import clip_va, matched_pairs

VALENCE, AROUSAL = -2, -1  # positions of V and A in a tuple


def _review_errors(pred: dict[str, list[tuple]], gold, subtask: int, field: int) -> np.ndarray:
    """(reviews, 2): sum of errors of `field` (VALENCE or AROUSAL) and number of matched pairs for each review of gold."""
    if not isinstance(gold, dict):
        gold = records_to_dict(gold, subtask)
    if pred.keys() - gold.keys():
        raise ValueError("Predictions contain IDs that are absent from gold")
    sums: dict[str, list[float]] = {}
    for sid, g in gold.items():
        s = sums.setdefault(review_id(sid), [0.0, 0])
        for p, q in matched_pairs(pred.get(sid, []), g):
            s[0] += p[field] - q[field]
            s[1] += 1
    arr = np.array(list(sums.values()), dtype=float).reshape(-1, 2)
    if arr[:, 1].sum() == 0:
        raise ValueError("No tuples match gold: the shift cannot be estimated")
    return arr


def _bootstrap_b(arr: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    boot = review_weights(len(arr), n_boot, seed) @ arr
    boot = boot[boot[:, 1] > 0]
    return boot[:, 0] / boot[:, 1]


def bootstrap_shift(
    pred: dict[str, list[tuple]], gold, subtask: int, field: int, *, n_boot: int = 10000, seed: int = 2026
) -> np.ndarray:
    """Values of b on bootstrap resamples of reviews; resamples without matched pairs are skipped.

    With the same seed the resamples for VALENCE and AROUSAL coincide: the i-th values come from the same reviews.
    """
    return _bootstrap_b(_review_errors(pred, gold, subtask, field), n_boot, seed)


def estimate_shift(
    pred: dict[str, list[tuple]], gold, subtask: int, field: int, *, n_boot: int = 10000, seed: int = 2026
) -> dict:
    """b = mean(pred - gold) of `field` (VALENCE or AROUSAL) over tuples matched with gold.

    gold: records from load_gold or dict[ID, tuples]. Estimate only on data the model
    was not trained on, and never on test.
    Returns b, n_pairs, se (bootstrap over reviews) and n_reviews (reviews with matched pairs).
    ValueError if there are no matched pairs. If they come from fewer than two reviews, the standard error
    cannot be estimated and se = inf: the rule |b| > 3*se then fails.
    """
    arr = _review_errors(pred, gold, subtask, field)
    total, n = arr.sum(axis=0)
    n_reviews = int((arr[:, 1] > 0).sum())
    se = float(_bootstrap_b(arr, n_boot, seed).std(ddof=1)) if n_reviews >= 2 else math.inf
    return {"b": float(total / n), "n_pairs": int(n), "se": se, "n_reviews": n_reviews}


def bootstrap_arousal_shift(pred: dict[str, list[tuple]], gold, subtask: int, **kwargs) -> np.ndarray:
    return bootstrap_shift(pred, gold, subtask, AROUSAL, **kwargs)


def estimate_arousal_shift(pred: dict[str, list[tuple]], gold, subtask: int, **kwargs) -> dict:
    return estimate_shift(pred, gold, subtask, AROUSAL, **kwargs)


def apply_va_shift(pred: dict[str, list[tuple]], b_v: float, b_a: float) -> dict[str, list[tuple]]:
    """Subtract b_v from valence and b_a from arousal, clip to [1, 9]. The input predictions are not modified."""
    if not (math.isfinite(b_v) and math.isfinite(b_a)):
        raise ValueError(f"Shifts must be finite numbers, got {b_v!r} and {b_a!r}")
    return clip_va({sid: [t[:-2] + (t[-2] - b_v, t[-1] - b_a) for t in ts] for sid, ts in pred.items()})


def apply_arousal_shift(pred: dict[str, list[tuple]], b: float) -> dict[str, list[tuple]]:
    """Subtract b from arousal and clip V and A to [1, 9]. The input predictions are not modified.

    ValueError if b, V or A is not finite. Compare with clip_va(pred), otherwise the gain
    includes the effect of clipping itself.
    """
    if not math.isfinite(b):
        raise ValueError(f"The shift must be a finite number, got {b!r}")
    return clip_va({sid: [t[:-1] + (t[-1] - b,) for t in ts] for sid, ts in pred.items()})
