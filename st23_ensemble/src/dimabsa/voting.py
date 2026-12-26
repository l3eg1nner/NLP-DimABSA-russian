"""Голосование нескольких ответов модели (self-consistency)."""
from __future__ import annotations

from statistics import mean


def vote(
    samples: list[list[tuple]],
    threshold: int | None = None,
    *,
    one_vote_per_sample: bool = True,
    ignore_case: bool = True,
) -> list[tuple]:
    """Оставить кортежи одного предложения, набравшие не меньше threshold голосов; VA усреднить.

    samples: по одному списку кортежей на каждый ответ. Пустой ответ тоже передаётся (как []),
        иначе порог по умолчанию len(samples)//2+1 окажется занижен.
    one_vote_per_sample: повтор ключа внутри ответа не голосует, берётся первое вхождение.
        False считает каждое вхождение отдельным голосом (так устроено слияние у nchellwig).
    ignore_case: сравнивать ключи без учёта регистра, как официальный оценщик: голоса за разные
        написания складываются, возвращается написание, встретившееся первым.
        False повторяет голосование nchellwig.
    """
    if not samples:
        raise ValueError("Нужен хотя бы один ответ")
    if threshold is None:
        threshold = len(samples) // 2 + 1
    if threshold < 1:
        raise ValueError("threshold должен быть не меньше 1")

    votes: dict[tuple, list[tuple]] = {}
    for sample in samples:
        seen = set()
        for t in sample:
            key = tuple(x.lower() for x in t[:-2]) if ignore_case else t[:-2]
            if one_vote_per_sample:
                if key in seen:
                    continue
                seen.add(key)
            votes.setdefault(key, []).append(t)
    # statistics.mean считает без накопления ошибки: иначе средние вида 7.125 округляются до сотых
    # не так, как в опубликованных файлах.
    return [
        ts[0][:-2] + (mean(t[-2] for t in ts), mean(t[-1] for t in ts))
        for ts in votes.values()
        if len(ts) >= threshold
    ]
