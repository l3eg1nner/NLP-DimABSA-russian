"""ST2 metric without normalisation, diagnostics and dev-based V/A calibration."""
import json
import re
import subprocess
import sys
from collections import defaultdict
from math import hypot, sqrt
from pathlib import Path

import numpy as np

from .data import DATA, EXTERNAL, SEED


def clip(x):
    return min(9., max(1., float(x)))


def unique(candidates):
    # If a span occurs twice in the text, the more confident candidate is kept.
    best = {}
    for pair in sorted(candidates, key=lambda x: -x[4]):
        best.setdefault((pair[0].lower(), pair[1].lower()), pair)
    return list(best.values())


def threshold_pairs(ranked, threshold, keep_one):
    # unique and rank have already sorted the pairs by decreasing confidence.
    return [p[:4] for i, p in enumerate(ranked) if p[4] >= threshold or (keep_one and i == 0)]


def adjust(predictions, shift=0., shift_v=0.):
    # The shift is subtracted before rounding, as when the answer is written.
    return [[(a, o, round(clip(v - shift_v), 2), round(clip(r - shift), 2))
             for a, o, v, r in pairs] for pairs in predictions]


def select(predictions, threshold):
    return adjust([threshold_pairs(unique(raw), threshold, keep_one=True) for raw in predictions])


def matches(row, pred):
    # The official script does not count a hit if the answer contains a duplicate.
    by_key = defaultdict(list)
    for a, o, v, r in pred:
        by_key[a.lower(), o.lower()].append((v, r))
    for a, o, v, r in row.pairs:
        found = by_key[a.lower(), o.lower()]
        if len(found) == 1:
            yield v, r, *found[0]


def counts(rows, predictions):
    """Counts gold pairs, predicted pairs, matches and the sum of match weights per review."""
    result = defaultdict(lambda: np.zeros(4))
    for x, pred in zip(rows, predictions, strict=True):
        hits = list(matches(x, pred))
        ctp = sum(max(0., 1 - hypot(v - pv, r - pr) / sqrt(128))
                  for v, r, pv, pr in hits if 1 <= pv <= 9 and 1 <= pr <= 9)
        result[x.review] += (len(x.pairs), len(pred), len(hits), ctp)
    return np.array(list(result.values()))


def score(rows, predictions):
    gold, n, hits, ctp = counts(rows, predictions).sum(0)
    return {"cf1": 2 * ctp / max(gold + n, 1), "pair_f1": 2 * hits / max(gold + n, 1),
            "va": ctp / max(1, hits), "precision": hits / max(1, n),
            "recall": hits / max(1, gold), "matches": int(hits)}


def f1(gold, pred):
    return 2 * len(gold & pred) / max(len(gold) + len(pred), 1)


def diagnose(rows, result):
    metrics = {}
    gold = {(x.id, a.lower(), o.lower()) for x in rows for a, o, *_ in x.pairs}
    aspects = {(x.id, a.lower()) for x, found in zip(rows, result["aspects"], strict=True)
               for a in found}
    metrics["aspect_f1"] = f1({(i, a) for i, a, _ in gold}, aspects)

    # With gold aspects given, only opinion extraction is measured.
    oracle = {(x.id, a.lower(), o.lower()) for x, pairs in zip(rows, result["oracle"], strict=True)
              for a, o, *_ in pairs}
    metrics["oracle_f1"] = f1(gold, oracle)

    for length in (1, 2, 3):
        g = {k for k in gold if min(len(k[2].split()), 3) == length}
        p = {k for k in oracle if min(len(k[2].split()), 3) == length}
        metrics[f"op_{length}"] = f1(g, p)
    return metrics


def bootstrap(n):
    return np.random.default_rng(SEED).integers(n, size=(2000, n))


def calibration(dev, pred):
    """V and A shifts from exact matches. The bootstrap resamples whole reviews."""
    reviews = defaultdict(lambda: np.zeros(3))
    for row, pairs in zip(dev, pred, strict=True):
        totals = reviews[row.review]
        for v, a, pv, pa in matches(row, pairs):
            totals += (pv - v, pa - a, 1)

    data = np.array(list(reviews.values())).reshape(-1, 3)
    if np.count_nonzero(data[:, 2]) < 2:
        return 0., 0.

    sums = data.sum(axis=0)
    bias = sums[:2] / sums[2]
    samples = data[bootstrap(len(data))].sum(axis=1)
    samples = samples[samples[:, 2] > 0]
    se = (samples[:, :2] / samples[:, 2:]).std(axis=0, ddof=1)
    return tuple(np.where(abs(bias) > 3 * se, bias, 0.).tolist())


def write_jsonl(path, rows, predictions):
    with Path(path).open("w", encoding="utf-8") as file:
        for x, pred in zip(rows, predictions, strict=True):
            triplets = [{"Aspect": a, "Opinion": o, "VA": f"{v:.2f}#{r:.2f}"}
                        for a, o, v, r in pred]
            print(json.dumps({"ID": x.id, "Triplet": triplets}, ensure_ascii=False), file=file)


def official(lang, rows, predictions, path):
    write_jsonl(path, rows, predictions)
    script = EXTERNAL / "evaluation_script/metrics_subtask_1_2_3.py"
    gold = DATA / lang / f"{lang}_restaurant_test_task2.jsonl"
    output = subprocess.check_output([sys.executable, str(script), "-t", "2",
                                      "-g", str(gold), "-p", str(path)], text=True)
    value = float(re.search(r"cF1: ([\d.]+)", output)[1])
    if abs(value - score(rows, predictions)["cf1"]) > 0.000051:
        raise ValueError(f"Mismatch with the official scorer\n{output}")
    return value
