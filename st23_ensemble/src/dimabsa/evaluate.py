"""Официальный формат, вызов официального оценщика и быстрая cF1 для бутстрэпа."""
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
# Об этих ошибках скрипт только пишет в stdout, пропускает строку или пару и всё равно выдаёт cF1.
SCRIPT_ERRORS = ("An unknown error occurred", "JSON parsing error", "Failed to parse VA")


def clip_va(preds: dict[str, list[tuple]]) -> dict[str, list[tuple]]:
    """Обрезать V и A до [1, 9]: за пределами оценщик ставит 0. Исходные предсказания не меняются.

    NaN и бесконечность — ошибка, а не граница диапазона.
    """
    def clip(sid, x):
        if not math.isfinite(x):
            raise ValueError(f"{sid}: V или A не конечны: {x!r}")
        return min(9.0, max(1.0, x))
    return {sid: [t[:-2] + (clip(sid, t[-2]), clip(sid, t[-1])) for t in ts] for sid, ts in preds.items()}


def to_records(preds: dict[str, list[tuple]], subtask: int) -> list[dict]:
    """Предсказания в официальном формате, VA как "%.2f#%.2f".

    ValueError, если текстовые поля не строки или V и A не конечные числа. Диапазон не обрезается.
    """
    fields = KEY_FIELDS[subtask]
    records = []
    for sid, tuples in preds.items():
        items = []
        for t in tuples:
            if len(t) != len(fields) + 2:
                raise ValueError(f"{sid}: длина кортежа {len(t)} не подходит для подзадачи {subtask}")
            if not all(isinstance(x, str) for x in t[:-2]):
                raise ValueError(f"{sid}: текстовые поля должны быть строками: {t!r}")
            if not all(isinstance(x, numbers.Real) and math.isfinite(x) for x in t[-2:]):
                raise ValueError(f"{sid}: V и A должны быть конечными числами: {t!r}")
            items.append({**dict(zip(fields, t)), "VA": "%.2f#%.2f" % t[-2:]})
        records.append({"ID": sid, LIST_KEY[subtask]: items})
    return records


def score(pred_records: list[dict], gold_records: list[dict], subtask: int, eval_script_path) -> dict:
    """cF1 и остальные числа официального скрипта (доли, не проценты), без --do_norm.

    Скрипту нужен scipy в том же окружении. TP в ответе — непрерывный (сумма качеств VA).
    """
    if subtask not in KEY_FIELDS:
        raise ValueError("score поддерживает подзадачи 2 и 3")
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
        raise RuntimeError(f"Оценщик завершился с ошибкой:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return ast.literal_eval(proc.stdout.rsplit(marker, 1)[1].strip())


def _key(t: tuple) -> tuple:
    return tuple(x.lower() for x in t[:-2])


def matched_pairs(pred: list[tuple], gold: list[tuple]) -> list[tuple[tuple, tuple]]:
    """Пары (pred, gold) одного предложения по правилам оценщика.

    Ключи без учёта регистра; если ключ предсказан дважды, попадания нет.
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
    """1 − расстояние по VA / √128; предсказание округляется до двух знаков, как в отправке."""
    # Не round(): у чисел numpy он округляет иначе, чем "%.2f" в to_records.
    v, a = float("%.2f" % pred[-2]), float("%.2f" % pred[-1])
    if not (1.0 <= v <= 9.0 and 1.0 <= a <= 9.0):
        return 0.0
    return max(0.0, 1.0 - math.sqrt((v - gold[-2]) ** 2 + (a - gold[-1]) ** 2) / D_MAX)


def sentence_counts(pred: list[tuple], gold: list[tuple]) -> tuple[float, int, int]:
    """(непрерывный TP, число предсказаний, число gold) одного предложения."""
    return sum(va_quality(p, g) for p, g in matched_pairs(pred, gold)), len(pred), len(gold)


def fast_cf1(preds: dict[str, list[tuple]], gold: dict[str, list[tuple]]) -> float:
    """cF1 = 2·cTP / (число предсказаний + число gold); совпадает с официальным скриптом."""
    tp = n_pred = n_gold = 0
    for sid in gold.keys() | preds.keys():
        c = sentence_counts(preds.get(sid, []), gold.get(sid, []))
        tp, n_pred, n_gold = tp + c[0], n_pred + c[1], n_gold + c[2]
    return 2 * tp / (n_pred + n_gold) if tp else 0.0
