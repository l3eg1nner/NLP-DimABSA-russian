"""Действует ли адаптер внутри vLLM.

Если имена весов не совпали с модулями модели, vLLM молча отвечает базовой моделью. Поэтому до генерации
сравниваем логарифмы вероятностей с адаптером и без него на одинаковых промптах при температуре 0.

Почему такой порог. Если адаптер не применён, vLLM прибавляет к выходу слоёв ноль, вычисления те же и разница
равна шуму видеокарты. Шум измеряется тут же: базовая модель считается дважды. Запас в три раза и минимум 0.02
нужны, потому что логиты хранятся в bf16 (шаг сетки для значений 16–32 равен 0.125): сдвиг одного логита из 20
на один шаг даёт в среднем 0.006. Настоящий адаптер меняет все логиты. На SmolLM2-135M (CPU, те же данные, lr, r и
alpha) разница после шести шагов быстрой проверки была 0.34, в 17 раз выше порога. На Mistral не измерено.
"""
from __future__ import annotations

MIN_EFFECT = 0.02
NOISE_FACTOR = 3.0


def mean_difference(a: list[tuple[list[int], list[dict]]], b: list[tuple[list[int], list[dict]]]) -> dict:
    """Средняя |разность| логарифмов вероятности общих токенов. a и b: (токены ответа, {токен: logprob} на позицию).

    Позиции сравниваются, пока контекст одинаковый: до первого места, где ответы разошлись, включительно.
    """
    diffs, positions = [], 0
    for (tokens_a, probs_a), (tokens_b, probs_b) in zip(a, b, strict=True):
        for i, (x, y) in enumerate(zip(probs_a, probs_b)):
            if tokens_a[:i] != tokens_b[:i]:
                break
            positions += 1
            # Нет ни одного общего токена в двадцатке лучших — разница заведомо большая.
            diffs += [abs(x[t] - y[t]) for t in x.keys() & y.keys()] or [10.0]
    if not diffs:
        raise RuntimeError("vLLM не вернул logprobs, проверить адаптер нельзя")
    return {"mean": sum(diffs) / len(diffs), "max": max(diffs), "positions": positions}


def check_adapter(probe, prompts: list[list[int]]) -> dict:
    """probe(токены промпта, с адаптером ли) -> (токены ответа, logprobs по позициям, текст)."""
    # Порядок «база, адаптер, база»: так в шум попадает и смена адаптера в движке.
    first, tuned, again = ([probe(ids, use) for ids in prompts] for use in (False, True, False))
    strip = lambda rows: [r[:2] for r in rows]
    effect, noise = mean_difference(strip(first), strip(tuned)), mean_difference(strip(first), strip(again))
    threshold = max(MIN_EFFECT, NOISE_FACTOR * noise["mean"])
    return {"active": effect["mean"] > threshold, "effect": effect, "noise": noise, "threshold": threshold,
            "prompts": len(prompts), "base_texts": [r[2] for r in first], "adapter_texts": [r[2] for r in tuned]}


def explain(result: dict, smoke_test: bool) -> str:
    text = (f"разница logprobs с адаптером и без него {result['effect']['mean']:.4f} при пороге "
            f"{result['threshold']:.4f} (шум базовой модели {result['noise']['mean']:.4f})")
    if result["active"]:
        return "Адаптер действует: " + text
    text = "vLLM отвечает как базовая модель, адаптер не действует: " + text
    if smoke_test and result["effect"]["mean"] > result["noise"]["mean"]:
        text += (". В быстром режиме всего несколько шагов обучения, и разница выше шума: возможно, адаптер просто почти "
                 "не обучен. Пришлите эти числа; чтобы проверить остальной путь, поставьте require_adapter_effect=False")
    else:
        text += (". Скорее всего, имена весов не совпали с модулями vLLM. Ответы базовой модели считать бессмысленно, "
                 "поэтому генерация не начата. Пришлите лог этого этапа")
    return text
