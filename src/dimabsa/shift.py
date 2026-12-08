"""Поправка постоянного сдвига arousal."""
from __future__ import annotations

import math

import numpy as np

from .bootstrap import review_weights
from .data import records_to_dict, review_id
from .evaluate import clip_va, matched_pairs


def _review_errors(pred: dict[str, list[tuple]], gold, subtask: int) -> np.ndarray:
    """(отзывы, 2): сумма ошибок arousal и число совпавших пар каждого отзыва gold."""
    if not isinstance(gold, dict):
        gold = records_to_dict(gold, subtask)
    if pred.keys() - gold.keys():
        raise ValueError("В предсказаниях есть ID, которых нет в gold")
    sums: dict[str, list[float]] = {}
    for sid, g in gold.items():
        s = sums.setdefault(review_id(sid), [0.0, 0])
        for p, q in matched_pairs(pred.get(sid, []), g):
            s[0] += p[-1] - q[-1]
            s[1] += 1
    arr = np.array(list(sums.values()), dtype=float).reshape(-1, 2)
    if arr[:, 1].sum() == 0:
        raise ValueError("Нет кортежей, совпавших с gold: сдвиг оценить нельзя")
    return arr


def _bootstrap_b(arr: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    boot = review_weights(len(arr), n_boot, seed) @ arr
    boot = boot[boot[:, 1] > 0]
    return boot[:, 0] / boot[:, 1]


def bootstrap_arousal_shift(
    pred: dict[str, list[tuple]], gold, subtask: int, *, n_boot: int = 10000, seed: int = 2026
) -> np.ndarray:
    """Значения b на бутстрэп-выборках отзывов; выборки без совпавших пар пропущены."""
    return _bootstrap_b(_review_errors(pred, gold, subtask), n_boot, seed)


def estimate_arousal_shift(
    pred: dict[str, list[tuple]], gold, subtask: int, *, n_boot: int = 10000, seed: int = 2026
) -> dict:
    """b = среднее(pred_a − gold_a) по кортежам, совпавшим с gold.

    gold: записи из load_gold или dict[ID, кортежи]. Оценивать только по данным, на которых
    модель не обучалась, и никогда по test.
    Возвращает b, n_pairs, se (бутстрэп по отзывам) и n_reviews (отзывы с совпавшими парами).
    Если совпавших пар нет, ValueError. Если они меньше чем из двух отзывов, погрешность
    оценить нельзя и se = inf: правило |b| > 3·se тогда не выполняется.
    """
    arr = _review_errors(pred, gold, subtask)
    total, n = arr.sum(axis=0)
    n_reviews = int((arr[:, 1] > 0).sum())
    se = float(_bootstrap_b(arr, n_boot, seed).std(ddof=1)) if n_reviews >= 2 else math.inf
    return {"b": float(total / n), "n_pairs": int(n), "se": se, "n_reviews": n_reviews}


def apply_arousal_shift(pred: dict[str, list[tuple]], b: float) -> dict[str, list[tuple]]:
    """Вычесть b из arousal и обрезать V и A до [1, 9]. Исходные предсказания не меняются.

    Если b, V или A не конечны, ValueError. Сравнивать нужно с clip_va(pred), иначе в прирост
    попадёт эффект самой обрезки.
    """
    if not math.isfinite(b):
        raise ValueError(f"Сдвиг должен быть конечным числом, получено {b!r}")
    return clip_va({sid: [t[:-1] + (t[-1] - b,) for t in ts] for sid, ts in pred.items()})
