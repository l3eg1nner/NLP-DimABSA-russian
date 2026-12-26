"""Pair selection. The outer fold is used neither to train the network nor to calibrate."""
import json
from collections import defaultdict
from itertools import combinations
from math import log1p

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from .data import SEED, folds, groups, inner_split, load, locate
from .metrics import adjust, score, select, threshold_pairs, unique
from .model import RECURRENT
from .train import SEEDS, folder, forward, name, run, train, trained, training_samples


def check_split(log, rows, ids, held, seed):
    valid = [x.id for x in rows if ids[x.id] in held]
    if log["ids"] != valid or log["seed"] != seed or list(held) != log["held"]:
        raise ValueError(f"Different split for {held}")

    group = dict(zip([x.id for x in rows], groups(rows), strict=True))
    parts = [log[key] for key in ("train", "stop", "ids")]
    if sorted(i for part in parts for i in part) != sorted(group):
        raise ValueError("Missing or duplicate IDs")

    for a, b in combinations(parts, 2):
        if {group[k] for k in a} & {group[k] for k in b}:
            raise ValueError("A review or its duplicate occurs in different parts")


def read_fold(variant, rows, ids, held, seed=SEED):
    log = json.loads((folder(variant, seed) / f"{name(held)}.json").read_text())
    check_split(log, rows, ids, held, seed)
    if log["variant"] != variant:
        raise ValueError("The folder contains a different model")
    return dict(zip(log["ids"], log["pairs"], strict=True))


def features(text, pairs, detailed, logits=False):
    aspects, opinions = defaultdict(float), defaultdict(float)
    for a, o, _, _, p, *_ in pairs:
        aspects[a] = max(aspects[a], p)
        opinions[o] = max(opinions[o], p)

    # For example, "tasty" and "very tasty" compete for the same boundary.
    def alternative(scores):
        return {s: max((p for t, p in scores.items() if s != t and (s in t or t in s)), default=0.)
                for s in scores}

    other_a, other_o = alternative(aspects), alternative(opinions)
    for a, o, v, _, p, *parts in pairs:
        (l, h), (i, j) = locate(text, a, o)
        gap = max(0, l - j, i - h)
        # Sigmoid values 0.99 and 0.999 are close, although the odds differ tenfold.
        if logits and detailed:
            parts = logit(np.clip(parts, 1e-5, 1 - 1e-5))
        confidence = [p, *parts] if detailed else [p]
        yield [*confidence, abs(v - 5), aspects[a] - p, opinions[o] - p,
               other_a[a], other_o[o], log1p(gap)]


def calibration_rows(variant, rows, ids, outer):
    for j in range(5):
        if j == outer:
            continue
        # For outer fold i, predictions on j come from a model trained without i and j.
        held = (j,) if outer is None else tuple(sorted((outer, j)))
        predictions = read_fold(variant, rows, ids, held)
        for row in rows:
            if ids[row.id] == j:
                yield row, unique(predictions[row.id])


def calibrate(variant, rows, ids, outer=None, detailed=None, logits=False, keep_one=True):
    """Fits pair selection on fold predictions, excluding the outer fold."""
    if detailed is None:
        detailed = variant in RECURRENT

    x, y = [], []
    for row, pairs in calibration_rows(variant, rows, ids, outer):
        gold = {(a.lower(), o.lower()) for a, o, *_ in row.pairs}
        x.extend(features(row.text, pairs, detailed, logits))
        y.extend((a.lower(), o.lower()) in gold for a, o, *_ in pairs)

    clf = LogisticRegression(random_state=SEED).fit(x, y)
    if clf.n_iter_.max() >= clf.max_iter:
        raise RuntimeError("Logistic regression did not converge")

    # The threshold is set to half of the train pair F1, about 0.6 / 2.
    return {"weights": clf.coef_[0].tolist(), "bias": float(clf.intercept_[0]),
            "threshold": .30, "detailed": detailed, "logits": logits, "keep_one": keep_one}


def suppress(row, answers):
    """Keeps the more confident of the pairs with conflicting boundaries."""

    def intersects(x, y):
        return max(x[0], y[0]) < min(x[1], y[1])

    kept, result = [], []
    for pair in answers:
        a, o = locate(row.text, *pair[:2])
        if intersects(a, o):
            continue
        # Several different opinions about one aspect are allowed.
        if any((a != b and intersects(a, b)) or (o != t and intersects(o, t)) for b, t in kept):
            continue
        kept.append((a, o))
        result.append(pair)
    return result


def rank(row, candidates, params):
    pairs = unique(candidates)
    if not pairs:
        return []
    x = list(features(row.text, pairs, params["detailed"], params["logits"]))
    probs = expit(np.array(x) @ params["weights"] + params["bias"])
    ranked = [(*pair[:4], p) for pair, p in zip(pairs, probs, strict=True)]
    return sorted(ranked, key=lambda x: -x[4])


def select_pairs(rows, raw, params):
    result = []
    for row, candidates in zip(rows, raw, strict=True):
        ranked = rank(row, candidates, params)
        answers = threshold_pairs(ranked, params["threshold"], params["keep_one"])
        result.append(suppress(row, answers) if params["detailed"] else answers)
    return result


def decode(rows, raw, params, shift=0., shift_v=0.):
    return adjust(select_pairs(rows, raw, params), shift, shift_v)


def fold_predictions(variant, seeds, detailed=None, data=None, logits=False, keep_one=True):
    """Yields predictions on the outer folds for each seed."""
    run(variant, seeds)
    rows = load()
    ids = folds(rows)

    for i in range(5):
        valid = [x for x in rows if ids[x.id] == i]
        params = calibrate(variant, rows, ids, i, detailed, logits, keep_one)
        for seed in seeds:
            if data is None:
                saved = read_fold(variant, rows, ids, (i,), seed)
                raw = [saved[x.id] for x in valid]
            else:
                # After rounding the encoder weights, fold predictions are recomputed.
                raw = forward(trained(variant, seed, (i,)), valid, data)
            yield i, seed, valid, decode(valid, raw, params)


def evaluate(variant, seeds=(SEED,), **options):
    return pd.DataFrame([
        {"model": variant, "seed": seed, "fold": fold, **score(rows, answers)}
        for fold, seed, rows, answers in fold_predictions(variant, seeds, **options)
    ])


def compare_on_fold(variant, fold, data, extra, additional=(), lr=.001):
    """Compares learning rates and training data (experiments 02 and 05) without fitting the calibrator."""
    rows = load()
    ids = folds(rows)
    fit, stop = inner_split([x for x in rows if ids[x.id] != fold])
    valid = [x for x in rows if ids[x.id] == fold]
    results = []

    for seed in SEEDS:
        samples = training_samples(fit, data, extra, additional)
        net, history, epoch = train(variant, samples, stop, data, seed, lr=lr)
        pred = select(forward(net, valid, data), .5)
        results.append({"model": variant, "fold": fold, "seed": seed, "lr": lr, "epoch": epoch,
                        "validation": history[epoch - 1]["val_cf1"], **score(valid, pred)})
    return pd.DataFrame(results)
