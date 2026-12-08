"""Разбор ответа модели в кортежи и фильтрация, с тем же результатом, что у авторов.

Неточные цитаты удаляются. Починка — отдельный эксперимент, для неё сохраняются сырые ответы.
"""
from __future__ import annotations

import ast
import math
import re

_VA = r"'?([1-9](?:\.[0-9][0-9]?)?)'?"
_STR = r"'(.+?)'"


def _patterns(subtask: int) -> dict:
    body = ", ".join([_STR] * (subtask) + [_VA] * 2)  # ST2: 2 строки, ST3: 3 строки
    return {"(": re.compile(rf"\({body}\)"), "[": re.compile(rf"\[{body}\]")}


_PATTERNS = {2: _patterns(2), 3: _patterns(3)}


def parse_answer(text: str, subtask: int) -> tuple[list[tuple], list[dict]]:
    """Кортежи из строк и список неразобранных кусков с причинами.

    Кортеж, не подходящий под шаблон, пропускается. Если не подошёл ни один, ответ читается как литерал Python:
    так находятся кортежи, где строка записана в двойных кавычках. У авторов здесь eval, у нас ast.literal_eval.
    Оборванный ответ (без закрывающей скобки списка) у авторов теряется целиком, у нас тоже.
    """
    body = text.strip()
    if body.startswith("[") and body.endswith("]"):
        body = body[1:-1]
    if not body:
        return [], []
    opening, closing = ("[", "]") if "[" in body else ("(", ")")
    found, rejected = [], []
    for piece in body.split(f"{closing}, {opening}"):
        piece = piece.strip()
        if not piece.startswith(opening):
            piece = opening + piece
        if not piece.endswith(closing):
            piece += closing
        if m := _PATTERNS[subtask][opening].match(piece):
            found.append(m.groups())
        else:
            rejected.append({"tuple": piece, "reason": "unparsed"})
    if found:
        return found, rejected
    try:
        parsed = ast.literal_eval(body if body.startswith("[") else f"[{body}]")
    except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
        return [], rejected
    if not isinstance(parsed, list):
        return [], rejected
    found, rejected = [], []
    for t in parsed:
        if isinstance(t, tuple) and len(t) == subtask + 2 and all(isinstance(x, str) for x in t):
            found.append(t)
        else:
            rejected.append({"tuple": repr(t), "reason": "bad_type"})
    return found, rejected


def clean_tuples(raw: list[tuple], sentence: str, allow_null: bool = False) -> tuple[list[tuple], list[dict]]:
    """Кортежи одного ответа для голосования и список удалённых с причинами.

    Порядок действий авторов, отдельно для каждого ответа и до голосования: обрезать VA до [1, 9], удалить NULL,
    удалить кортежи, чьих строк нет в тексте (без учёта регистра), удалить повторы ключа внутри ответа.
    """
    kept, dropped, seen, low = [], [], set(), sentence.lower()
    try:
        values = [tuple(float(x) for x in t[-2:]) for t in raw]
    except ValueError:
        # У авторов нечисловой VA обнуляет весь ответ: исключение ловится снаружи.
        return [], [{"tuple": list(t), "reason": "bad_va"} for t in raw]
    for t, va in zip(raw, values):
        # Категория (ST3) не цитата, её не трогаем.
        aspect, opinion = t[0].replace("\\'", "'"), t[-3].replace("\\'", "'")
        key = (aspect, *t[1:-3], opinion)
        if not all(map(math.isfinite, va)):
            reason = "bad_va"  # у авторов nan и inf превратились бы в 9.00
        elif not allow_null and "NULL" in (aspect, opinion):
            reason = "null"
        elif any(s != "NULL" and s.lower() not in low for s in (aspect, opinion)):
            reason = "not_in_text"
        elif key in seen:
            reason = "duplicate"
        else:
            seen.add(key)
            kept.append((*key, *(round(max(1.0, min(9.0, x)), 2) for x in va)))
            continue
        dropped.append({"tuple": list(t), "reason": reason})
    return kept, dropped
