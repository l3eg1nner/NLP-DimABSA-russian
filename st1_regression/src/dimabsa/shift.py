"""Calibration on designated TRAIN/DEV labels."""
from collections import defaultdict

import numpy as np
from scipy.spatial.distance import cdist


def grouped_bootstrap(values, groups, statistic, seed=2026, samples=2000):
    indices = defaultdict(list)
    for i, group in enumerate(groups):
        indices[group].append(i)
    blocks = list(indices.values())
    if len(blocks) < 2:
        raise ValueError("Group bootstrap requires at least two reviews")
    rng = np.random.default_rng(seed)
    return np.array([statistic(values[np.concatenate([blocks[i] for i in draw])])
                     for draw in rng.integers(len(blocks), size=(samples, len(blocks)))])


def fit_shift(prediction, gold, groups, seed=2026, axis=1):
    """Mean error of arousal (axis=1) or valence (axis=0) with the 3 SE rule."""
    errors = prediction[:, axis] - gold[:, axis]
    draws = grouped_bootstrap(errors, groups, np.mean, seed)
    bias, se = float(errors.mean()), float(draws.std(ddof=1))
    return {"bias": bias, "se": se, "ci95": np.quantile(draws, [.025, .975]).tolist(),
            "apply": abs(bias) > 3 * se, "n": len(errors), "seed": seed}


def shift(prediction, bias, valence=0.):
    """Subtract the arousal bias and, if given, the valence bias."""
    return np.clip(prediction - [valence, bias], 1, 9)


def fit_linear(prediction, gold):
    p, g = prediction - prediction.mean(0), gold - gold.mean(0)
    denominator = (p * p).sum(0)
    slope = np.divide((p * g).sum(0), denominator, out=np.zeros(2), where=denominator > 0)
    return {"slope": slope.tolist(), "intercept": (gold.mean(0) - slope * prediction.mean(0)).tolist()}


def linear(prediction, coefficients):
    return np.clip(prediction * coefficients["slope"] + coefficients["intercept"], 1, 9)


def sinkhorn(prediction, train_gold, epsilon=1., iterations=10000, tolerance=1e-8):
    """Balanced uniform 2D transport with barycentric projection."""
    kernel = np.exp(-cdist(prediction, train_gold, "sqeuclidean") / epsilon)
    a, b = 1 / len(prediction), 1 / len(train_gold)
    v = np.ones(len(train_gold))
    for _ in range(iterations):
        u = a / (kernel @ v)
        v = b / (kernel.T @ u)
        if np.max(np.abs(u * (kernel @ v) - a)) < tolerance:
            return np.clip((kernel @ (v[:, None] * train_gold)) / (kernel @ v)[:, None], 1, 9)
    raise RuntimeError("Sinkhorn transport did not converge")
