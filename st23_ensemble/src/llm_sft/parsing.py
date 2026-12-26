"""Parsing of a model answer into tuples and filtering, with the same result as in the authors' code.

Inexact quotes are removed.
"""
from __future__ import annotations

import ast
import math
import re

_VA = r"'?([1-9](?:\.[0-9][0-9]?)?)'?"
_STR = r"'(.+?)'"


def _patterns(subtask: int) -> dict:
    body = ", ".join([_STR] * (subtask) + [_VA] * 2)  # ST2: 2 strings, ST3: 3 strings
    return {"(": re.compile(rf"\({body}\)"), "[": re.compile(rf"\[{body}\]")}


_PATTERNS = {2: _patterns(2), 3: _patterns(3)}


def parse_answer(text: str, subtask: int) -> tuple[list[tuple], list[dict]]:
    """Tuples of strings and a list of unparsed pieces with reasons.

    A tuple that does not fit the template is skipped. If none fits, the answer is read as a literal of Python:
    this recovers tuples with strings in double quotes. The authors use eval here, we use ast.literal_eval.
    A truncated answer (without the closing bracket of the list) is lost as a whole in the authors' code, and here too.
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
    """Tuples of one answer for voting and a list of removed ones with reasons.

    The authors' order of steps, for each answer separately and before voting: clip VA to [1, 9], remove NULL,
    remove tuples whose strings are not in the text (case-insensitive), remove repeated keys within the answer.
    """
    kept, dropped, seen, low = [], [], set(), sentence.lower()
    try:
        values = [tuple(float(x) for x in t[-2:]) for t in raw]
    except ValueError:
        # In the authors' code a non-numeric VA empties the whole answer: the exception is caught outside.
        return [], [{"tuple": list(t), "reason": "bad_va"} for t in raw]
    for t, va in zip(raw, values):
        # The category (ST3) is not a quote, it is left as is.
        aspect, opinion = t[0].replace("\\'", "'"), t[-3].replace("\\'", "'")
        key = (aspect, *t[1:-3], opinion)
        if not all(map(math.isfinite, va)):
            reason = "bad_va"  # in the authors' code nan and inf would become 9.00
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
