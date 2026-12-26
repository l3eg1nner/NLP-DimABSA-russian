"""Analysis of stored answers and predictions for the analysis.ipynb notebooks. No GPU needed, nothing is selected here."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .data import read_jsonl, records_to_dict
from .evaluate import fast_cf1, matched_pairs, va_quality


# ---------- Loading ----------
def load_predictions(path, subtask: int) -> dict[str, list[tuple]]:
    return records_to_dict(read_jsonl(path), subtask)


def load_answers(run_dir, split: str, n_samples: int) -> list[dict[str, list[tuple]]]:
    """Parsed answers of one run with sample numbers 0…n_samples-1."""
    path, = Path(run_dir).rglob(f"parsed_answers_{split}.jsonl*")
    out: list[dict] = [{} for _ in range(n_samples)]
    for r in read_jsonl(path):
        if r["sample"] < n_samples:
            out[r["sample"]][r["id"]] = [tuple(t) for t in r["tuples"]]
    return out


def epoch_losses(run_dir) -> dict[str, list[float]]:
    """Losses of a run: training mean per epoch and dev loss after each epoch."""
    meta = json.loads((Path(run_dir) / "train_meta.json").read_text(encoding="utf-8"))
    per = meta["steps_per_epoch"]
    loss = [h["loss"] for h in meta["history"]]
    return {"train": [float(np.mean(loss[i:i + per])) for i in range(0, len(loss), per)],
            "dev": [v["loss"] for v in meta["val_history"]]}


# ---------- Decomposition of cF1 ----------
def pair_key(t: tuple) -> tuple[str, str]:
    """Aspect and opinion, case-insensitive; the third field from the end is the opinion in both ST2 and ST3."""
    return t[0].lower(), t[-3].lower()


def drop_category(preds: dict) -> dict:
    """ST3 tuples as ST2 tuples; a pair repeated with another category is counted once."""
    return {s: list({pair_key(t): (t[0], *t[-3:]) for t in reversed(ts)}.values())[::-1] for s, ts in preds.items()}


def breakdown(preds: dict, gold: dict) -> dict:
    """cF1 = (F1 of (aspect, opinion) pairs) x (category accuracy among matched pairs) x (VA quality of matched tuples)."""
    pairs_p, pairs_g = drop_category(preds), drop_category(gold)
    n_pairs = sum(len(matched_pairs(pairs_p.get(s, []), g)) for s, g in pairs_g.items())
    hits = [x for s, g in gold.items() for x in matched_pairs(preds.get(s, []), g)]
    n_pred, n_gold = (sum(map(len, x.values())) for x in (preds, gold))
    return {"n_pred": n_pred, "n_pairs": n_pairs, "pair_f1": 2 * n_pairs / (n_pred + n_gold),
            "category": len(hits) / n_pairs, "va": float(np.mean([va_quality(p, g) for p, g in hits])),
            "cf1": fast_cf1(preds, gold)}


def perfect(preds: dict, gold: dict, *, category: bool = False, va: bool = False) -> dict:
    """Upper bound: category and/or VA of matched pairs replaced by the gold values. Diagnostic only."""
    out = {}
    for s, ts in preds.items():
        by_pair = {pair_key(g): g for g in gold[s]}
        out[s] = []
        for t in ts:
            g = by_pair.get(pair_key(t))
            if g:
                t = (t[0], *(g if category else t)[1:-3], t[-3], *(g if va else t)[-2:])
            out[s].append(t)
    return out


def category_pairs(preds: dict, gold: dict) -> list[tuple[str, tuple, tuple]]:
    """(sentence, predicted tuple, gold tuple) for every matched ST3 pair, with a correct or incorrect category."""
    out = []
    for s, ts in preds.items():
        by_pair = {pair_key(g): g for g in gold[s]}
        out += [(s, t, by_pair[pair_key(t)]) for t in ts if pair_key(t) in by_pair]
    return out


# ---------- Voting of two models ----------
def contested(first: list[dict], second: list[dict], gold: dict) -> dict[str, tuple[int, int]]:
    """What a mix of two models changes relative to voting of the first one alone: (correct, spurious) tuples.

    The threshold is always a strict majority. both: kept by the first model and by the mix; dropped: kept by the first model, rejected by the mix,
    added: no majority in the first model, added by the mix.
    """
    def votes(answers, s):
        return Counter(k for a in answers for k in {tuple(x.lower() for x in t[:-2]) for t in a[s]})
    out = {"both": [0, 0], "dropped": [0, 0], "added": [0, 0]}
    n = len(first)
    for s, g in gold.items():
        true = {tuple(x.lower() for x in t[:-2]) for t in g}
        a, b = votes(first, s), votes(second, s)
        for k in a.keys() | b.keys():
            single, mix = a[k] > n // 2, a[k] + b[k] > (n + len(second)) // 2
            if single or mix:
                out["both" if single and mix else "dropped" if single else "added"][k not in true] += 1
    return {k: tuple(v) for k, v in out.items()}


# ---------- VA ----------
def arousal_by_polarity(groups: dict[str, dict]) -> dict[str, dict[str, np.ndarray]]:
    """{group: {"positive": arousal, "negative": arousal}}; polarity is taken from the valence of the tuples themselves (from 5)."""
    out = {}
    for name, corpus in groups.items():
        va = np.array([t[-2:] for ts in corpus.values() for t in ts])
        out[name] = {"positive": va[va[:, 0] >= 5, 1], "negative": va[va[:, 0] < 5, 1]}
    return out


def matched_arousal(preds: dict, gold: dict, shifted: dict | None = None) -> dict[str, dict]:
    """Arousal of matched tuples: gold, prediction and, if given, shifted prediction. Polarity is taken from gold."""
    sources = {"gold": None, "pred": preds} | ({"shifted": shifted} if shifted else {})
    out = {k: {"positive": [], "negative": []} for k in sources}
    for name, source in sources.items():
        for s, g in gold.items():
            for p, q in matched_pairs((source or preds).get(s, []), g):
                out[name]["positive" if q[-2] >= 5 else "negative"].append((p if source else q)[-1])
    return {k: {pol: np.array(x) for pol, x in v.items()} for k, v in out.items()}
