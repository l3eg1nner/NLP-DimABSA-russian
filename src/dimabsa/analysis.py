"""Разбор готовых ответов и предсказаний для ноутбуков analysis.ipynb экспериментов 03–05. GPU не нужен, выбора здесь нет."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .data import read_jsonl, records_to_dict
from .evaluate import fast_cf1, matched_pairs, va_quality


# ---------- Чтение ----------
def load_predictions(path, subtask: int) -> dict[str, list[tuple]]:
    return records_to_dict(read_jsonl(path), subtask)


def load_answers(run_dir, split: str, n_samples: int) -> list[dict[str, list[tuple]]]:
    """Разобранные ответы запуска ноутбука с номерами 0…n_samples-1."""
    path, = Path(run_dir).rglob(f"parsed_answers_{split}.jsonl")
    out: list[dict] = [{} for _ in range(n_samples)]
    for r in read_jsonl(path):
        if r["sample"] < n_samples:
            out[r["sample"]][r["id"]] = [tuple(t) for t in r["tuples"]]
    return out


def epoch_losses(run_dir) -> dict[str, list[float]]:
    """Потери запуска: среднее на train за каждую эпоху и на dev после неё."""
    meta = json.loads((Path(run_dir) / "train_meta.json").read_text(encoding="utf-8"))
    per = meta["steps_per_epoch"]
    loss = [h["loss"] for h in meta["history"]]
    return {"train": [float(np.mean(loss[i:i + per])) for i in range(0, len(loss), per)],
            "dev": [v["loss"] for v in meta["val_history"]]}


# ---------- Из чего складывается cF1 ----------
def pair_key(t: tuple) -> tuple[str, str]:
    """Аспект и мнение без учёта регистра; третье с конца поле — мнение и в ST2, и в ST3."""
    return t[0].lower(), t[-3].lower()


def drop_category(preds: dict) -> dict:
    """Кортежи ST3 как кортежи ST2; повтор пары с другой категорией не считаем."""
    return {s: list({pair_key(t): (t[0], *t[-3:]) for t in reversed(ts)}.values())[::-1] for s, ts in preds.items()}


def breakdown(preds: dict, gold: dict) -> dict:
    """cF1 = (F1 пар «аспект, мнение») × (верность категории среди угаданных пар) × (качество VA угаданных кортежей)."""
    pairs_p, pairs_g = drop_category(preds), drop_category(gold)
    n_pairs = sum(len(matched_pairs(pairs_p.get(s, []), g)) for s, g in pairs_g.items())
    hits = [x for s, g in gold.items() for x in matched_pairs(preds.get(s, []), g)]
    n_pred, n_gold = (sum(map(len, x.values())) for x in (preds, gold))
    return {"n_pred": n_pred, "n_pairs": n_pairs, "pair_f1": 2 * n_pairs / (n_pred + n_gold),
            "category": len(hits) / n_pairs, "va": float(np.mean([va_quality(p, g) for p, g in hits])),
            "cf1": fast_cf1(preds, gold)}


def perfect(preds: dict, gold: dict, *, category: bool = False, va: bool = False) -> dict:
    """Потолок: у угаданных пар категория и (или) VA заменены на верные. Только диагностика."""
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
    """(предложение, предсказанный кортеж, gold-кортеж) для всех угаданных пар ST3, с верной и неверной категорией."""
    out = []
    for s, ts in preds.items():
        by_pair = {pair_key(g): g for g in gold[s]}
        out += [(s, t, by_pair[pair_key(t)]) for t in ts if pair_key(t) in by_pair]
    return out


# ---------- Голосование двух моделей ----------
def contested(first: list[dict], second: list[dict], gold: dict) -> dict[str, tuple[int, int]]:
    """Что смесь двух моделей меняет по сравнению с голосованием одной первой: (верных, лишних) кортежей.

    Порог всюду — строгое большинство. both — есть у первой и у смеси, dropped — у первой было, смесь отбросила,
    added — первая не набрала большинства, смесь добавила.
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
    """{группа: {"positive": arousal, "negative": arousal}}; полярность — по valence самих кортежей (от 5)."""
    out = {}
    for name, corpus in groups.items():
        va = np.array([t[-2:] for ts in corpus.values() for t in ts])
        out[name] = {"positive": va[va[:, 0] >= 5, 1], "negative": va[va[:, 0] < 5, 1]}
    return out


def matched_arousal(preds: dict, gold: dict, shifted: dict | None = None) -> dict[str, dict]:
    """Arousal угаданных кортежей: gold, предсказание и, если передано, предсказание со сдвигом. Полярность — по gold."""
    sources = {"gold": None, "pred": preds} | ({"shifted": shifted} if shifted else {})
    out = {k: {"positive": [], "negative": []} for k in sources}
    for name, source in sources.items():
        for s, g in gold.items():
            for p, q in matched_pairs((source or preds).get(s, []), g):
                out[name]["positive" if q[-2] >= 5 else "negative"].append((p if source else q)[-1])
    return {k: {pol: np.array(x) for pol, x in v.items()} for k, v in out.items()}
