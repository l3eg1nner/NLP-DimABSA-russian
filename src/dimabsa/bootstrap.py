"""Парный бутстрэп по отзывам (часть ID до двоеточия)."""
from __future__ import annotations

import numpy as np

from .data import review_id
from .evaluate import sentence_counts


def review_weights(n_reviews: int, n_boot: int, seed: int) -> np.ndarray:
    """Сколько раз каждый отзыв попал в каждую бутстрэп-выборку: (n_boot, n_reviews)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_reviews, np.full(n_reviews, 1 / n_reviews), size=n_boot).astype(float)


def review_counts(preds: dict[str, list[tuple]], gold: dict[str, list[tuple]]) -> np.ndarray:
    """(число отзывов, 3): cTP, число предсказаний, число gold. Порядок отзывов задаёт gold."""
    unknown = preds.keys() - gold.keys()
    if unknown:
        raise ValueError(f"Предсказания для неизвестных ID: {sorted(unknown)[:3]}")
    index: dict[str, int] = {}
    for sid in gold:
        index.setdefault(review_id(sid), len(index))
    out = np.zeros((len(index), 3))
    for sid, g in gold.items():
        out[index[review_id(sid)]] += sentence_counts(preds.get(sid, []), g)
    return out


def cf1_from_counts(counts: np.ndarray) -> np.ndarray:
    """cF1 по счётчикам формы (..., отзывы, 3)."""
    s = np.asarray(counts).sum(axis=-2)
    return 2 * s[..., 0] / np.maximum(s[..., 1] + s[..., 2], 1)


def bootstrap_diff_counts(
    counts_a, counts_b, n_boot: int = 10000, seed: int = 2026, alpha: float = 0.05
) -> dict:
    """Разность cF1(b) − cF1(a) и перцентильный интервал.

    Вход (отзывы, 3) или (варианты, отзывы, 3). Варианты (сиды инференса, случайные выборки
    ответов) не объединяются в одну систему: cF1 считается для каждого и усредняется внутри
    каждой бутстрэп-выборки. Отзывы для a и b берутся одни и те же.
    """
    a, b = (np.asarray(c, dtype=float) for c in (counts_a, counts_b))
    a, b = (c[None] if c.ndim == 2 else c for c in (a, b))
    if a.shape[1:] != b.shape[1:]:
        raise ValueError("У систем разное число отзывов")
    weights = review_weights(a.shape[1], n_boot, seed)

    def mean_cf1(c, w):
        tp = w @ c[:, :, 0].T
        total = w @ (c[:, :, 1] + c[:, :, 2]).T
        return (2 * tp / np.maximum(total, 1)).mean(axis=1)

    diffs = np.concatenate([
        mean_cf1(b, weights[i:i + 500]) - mean_cf1(a, weights[i:i + 500])
        for i in range(0, n_boot, 500)
    ])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    cf1_a, cf1_b = float(cf1_from_counts(a).mean()), float(cf1_from_counts(b).mean())
    return {"cf1_a": cf1_a, "cf1_b": cf1_b, "diff": cf1_b - cf1_a, "ci_low": float(lo),
            "ci_high": float(hi), "share_positive": float((diffs > 0).mean()),
            "n_reviews": a.shape[1], "n_boot": n_boot, "seed": seed}


def paired_bootstrap(
    preds_a: dict[str, list[tuple]], preds_b: dict[str, list[tuple]], gold: dict[str, list[tuple]],
    n_boot: int = 10000, seed: int = 2026, alpha: float = 0.05,
) -> dict:
    """Разность cF1(b) − cF1(a) двух систем на одних и тех же предложениях."""
    return bootstrap_diff_counts(
        review_counts(preds_a, gold), review_counts(preds_b, gold), n_boot, seed, alpha)
