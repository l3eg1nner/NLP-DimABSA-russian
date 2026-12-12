"""Разведка для эксперимента 08: границы цитат и голосование. Только train и dev, test не читается.

Запуск из корня репозитория: .venv/bin/python experiments/08_span_boundaries_vote_st2_st3/explore_dev.py
Печатает четыре раздела: разметка train и dev, варианты границ среди ответов, оценка правил, построчные изменения.
"""
from __future__ import annotations

import importlib.util
import re
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("exp06_for_08", ROOT / "experiments/06_mistral_gemma_joint_ensemble_st2_st3/run.py")
e6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e6)  # он же добавляет src в sys.path; данных при импорте не читает

from dimabsa.bootstrap import bootstrap_diff_counts, review_counts  # noqa: E402
from dimabsa.data import load_gold, read_jsonl, records_to_dict, review_id  # noqa: E402
from dimabsa.evaluate import clip_va, fast_cf1, score, to_records  # noqa: E402

TRACK = ROOT / "external/DimABSA2026/task-dataset/track_a"
SCRIPT = ROOT / "external/DimABSA2026/evaluation_script/metrics_subtask_1_2_3.py"
N_ANSWERS, ALPHAS = 15, (0.2, 0.3, 0.4, 0.5)
MODELS = {f"{m}{s}{x}": ROOT / f"experiments/{folder}/runs/{name}_rus-restaurant_st{t}_train_only_seed{s}"
          for x, t, folder in (("", 2, "03_mistral_gemma_train_only_st2"), ("t", 3, "05_mistral_gemma_ensemble_st3"))
          for m, name in (("M", "mistral-small-3.2-24b"), ("G", "gemma-3-27b")) for s in (0, 1)}
PAIRS = (("M0", "G0"), ("M1", "G1"), ("M0", "G1"), ("M1", "G0"))
SYSTEMS = {  # название → подзадача и модели
    2: {"восемь": list(MODELS), **{"+".join(p): list(p) for p in PAIRS}, "M0": ["M0"], "M1": ["M1"]},
    3: {"восемь": list(MODELS), **{"+".join(x + "t" for x in p): [x + "t" for x in p] for p in PAIRS}, "M0t": ["M0t"], "M1t": ["M1t"]},
}
RULES = {"как есть": (False, None), "A": (True, None)} | {f"B {a}": (False, a) for a in ALPHAS} | {f"A+B {a}": (True, a) for a in ALPHAS}

@lru_cache(None)
def words(s: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", s.lower()))


def load_answers(folder: Path) -> list[dict[str, list[tuple]]]:
    path, = folder.rglob("parsed_answers_dev.jsonl")
    out = [{} for _ in range(N_ANSWERS)]
    for r in read_jsonl(path):
        if r["sample"] < N_ANSWERS:
            out[r["sample"]][r["id"]] = [tuple(t) for t in r["tuples"]]
    return out


# ---------- Правила ----------
@lru_cache(None)
def nested(x: str, y: str) -> bool:
    """Одна цитата целиком входит в другую как подряд идущие слова."""
    a, b = sorted((words(x), words(y)), key=len)
    return any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))


def related(p: tuple, q: tuple) -> bool:
    return nested(p[0], q[0]) and nested(p[1], q[1])


def length(p: tuple) -> int:
    return len(words(p[0])) + len(words(p[1]))


def collect(pool: list[dict], sid: str) -> dict[tuple, dict[int, tuple]]:
    """Пара → {номер ответа: кортеж}; порядок по первой встрече."""
    votes: dict[tuple, dict] = {}
    for i, answer in enumerate(pool):
        for t in answer[sid]:
            votes.setdefault(e6.pair(t), {}).setdefault(i, t)
    return votes


def make_groups(votes: dict, threshold: int) -> list[tuple]:
    """[(центр, варианты с центром первым, голоса группы)].

    Центр — самая популярная из ещё не занятых пар; вариант сравнивается только с центром, поэтому цепочек нет.
    Пара, сама набравшая большинство, — отдельное упоминание: в чужую группу не входит
    (две такие пары хотя бы раз стоят в одном ответе вместе).
    """
    order = sorted(votes, key=lambda p: -len(votes[p]))
    used, out = set(), []
    for c in order:
        if c in used:
            continue
        group = [c] + [p for p in order if p not in used and p != c and len(votes[p]) < threshold and related(p, c)]
        used.update(group)
        out.append((c, group, len(set().union(*(votes[p] for p in group)))))
    return out


def apply_rule(pool: list[dict], union: bool, alpha: float | None) -> dict[str, list[tuple]]:
    """union — правило A, alpha — порог правила B. VA — среднее по голосам выбранной пары."""
    threshold, out = len(pool) // 2 + 1, {}
    for sid in pool[0]:
        votes = collect(pool, sid)
        out[sid] = []
        for c, group, n in make_groups(votes, threshold):
            if (n if union else len(votes[c])) < threshold:
                continue
            best = c
            if alpha is not None:
                ok = [p for p in group if len(votes[p]) >= alpha * n or p == c]
                best = min(ok, key=lambda p: (-length(p), -len(votes[p])))
            ts = list(votes[best].values())
            out[sid].append((ts[0][0], ts[0][-3], mean(t[-2] for t in ts), mean(t[-1] for t in ts)))
    return clip_va(out)


LEFT = re.compile(r"\b((?:всегда|в целом|будем|буду|так(?:ой|ая|ое|ие|ого|их|ую|им|ими|ом))\s+)$", re.I)


def extend_left(pred: dict[str, list[tuple]], text: dict[str, str]) -> dict[str, list[tuple]]:
    """Правило C: слово из LEFT прямо перед мнением входит в цитату. Список слов составлен по ошибкам на dev."""
    def one(sid, t):
        m = LEFT.search(text[sid][:max(text[sid].lower().find(t[1].lower()), 0)])
        return (t[0], m[1] + t[1], *t[2:]) if m else t
    return {sid: [one(sid, t) for t in ts] for sid, ts in pred.items()}


def as_pairs(models: list[str], answers: dict) -> list[dict]:
    return [a for m in models for a in answers[m, "pairs"]]


def with_category(pred: dict, models: list[str], answers: dict) -> dict:
    """Категория по ST3-ответам самой пары, как в 06; если их нет — по ST3-ответам её вариантов."""
    st3 = [a for m in models if m.endswith("t") for a in answers[m]]
    out = {}
    for sid, ts in pred.items():
        out[sid] = []
        for t in ts:
            p = e6.pair(t)
            voters = [{sid: [q for q in a[sid] if e6.pair(q) == p]} for a in st3]
            if not any(a[sid] for a in voters):
                voters = [{sid: [(t[0], q[1], *t[1:]) for q in a[sid] if related(e6.pair(q), p)]} for a in st3]
            out[sid] += e6.add_category({sid: [t]}, voters)[sid]
    return out


# ---------- 1. Разметка ----------
DEGREE = set("очень весьма достаточно довольно вполне слишком крайне безумно чуть немного абсолютно совсем не нет ни самый самая самое самые".split())
FRAME = r"всегда|в целом|буд(?:у|ем)|так(?:ой|ая|ое|ие|ого|их|ую)|тоже|также|действительно|просто|вообще"


def section_annotation(train: list[dict], dev: list[dict]) -> None:
    print("\n=== 1. Разметка train и dev ===")

    def stats(records):
        qs = [q for r in records for q in r.get("Triplet", r.get("Quadruplet"))]
        o, a = [words(q["Opinion"]) for q in qs], [words(q["Aspect"]) for q in qs]
        bare = [tuple(w for w in x if w not in DEGREE) or x for x in o]
        def share(z): return 100 * mean(len(x) > 1 for x in z)
        def avg(z): return mean(map(len, z))
        return {"многословных мнений, %": share(o), "слов в мнении": avg(o), "начинаются с «очень», %": 100 * mean(x[0] == "очень" for x in o),
                "многословных без усилителей и «не», %": share(bare), "слов без усилителей и «не»": avg(bare),
                "многословных аспектов, %": share(a), "слов в аспекте": avg(a),
                "слов в предложении": mean(len(words(r["Text"])) for r in records), "пар на предложение": len(qs) / len(records)}
    s, d = stats(train), stats(dev)
    by_review: dict[str, list] = {}
    for r in train:
        by_review.setdefault(review_id(r["ID"]), []).append(r)
    sizes = [len(x) for x in by_review.values()]
    rng = np.random.default_rng(2026)
    draws = [stats([train[i] for i in rng.integers(len(train), size=len(dev))]) for _ in range(2000)]
    print(f"отзывов train {len(sizes)}, dev {len({review_id(r['ID']) for r in dev})}, общих {len(by_review.keys() & {review_id(r['ID']) for r in dev})}")
    print("показатель | train | dev | доля случайных выборок 48 предложений train, где значение не меньше dev")
    for k in s:
        print(f"{k} | {s[k]:.2f} | {d[k]:.2f} | {mean(x[k] >= d[k] for x in draws):.3f}")
    for name, records in (("train", train), ("dev", dev)):
        count: dict[str, list[int]] = {}
        for r in records:
            for o in {q["Opinion"].lower() for q in r.get("Triplet", r.get("Quadruplet"))}:
                text, start = r["Text"].lower(), r["Text"].lower().find(o)
                inside = re.match(rf"({FRAME}|очень)\s+\w", o)
                before = re.search(rf"\b({FRAME}|очень)\s+$", text[:start])
                m = inside or before
                if m:
                    word = re.sub(r"^так.*", "такой*", m[1]) if m[1] != "также" else "также"
                    count.setdefault(word, [0, 0])[0 if inside else 1] += 1
        print(f"{name}: слово перед мнением [вошло, не вошло]:", dict(sorted(count.items())))


# ---------- 2. Варианты ----------
def section_variants(pool: list[dict], gold: dict) -> dict[str, list]:
    print("\n=== 2. Варианты границ среди 120 ответов, ST2 ===")
    threshold, base = len(pool) // 2 + 1, apply_rule(pool, False, None)
    boundary, split, rest, hits = [], [], [], []
    direction = {"точно": 0, "короче gold": 0, "длиннее gold": 0}
    for sid, g in gold.items():
        votes = collect(pool, sid)
        chosen = {e6.pair(t) for t in base[sid]}
        golds = {e6.pair(t) for t in g}
        for q in sorted(golds):
            direction["точно"] += len(votes.get(q, ()))
            for p in votes.keys() - golds:
                if related(p, q):
                    direction["короче gold" if length(p) < length(q) else "длиннее gold"] += len(votes[p])
            own = len(votes.get(q, ()))
            var = sorted((p for p in votes if p != q and related(p, q)), key=lambda p: -len(votes[p]))
            union = len(set().union(*(votes[p] for p in votes if p == q or related(p, q)), set()))
            if q in chosen:
                longer = [p for p in var if length(p) > length(q) and p not in chosen]
                hits.append((q, own, union, max(((len(votes[p]), p) for p in longer), default=(0, None)), var))
                continue
            taken = [p for p in var if p in chosen and p not in golds]
            if taken:
                boundary.append((q, own, taken[0], len(votes[taken[0]]), union))
            elif union >= threshold and not any(p in chosen for p in var):
                split.append((q, own, union, [(p, len(votes[p])) for p in var[:4]]))
            else:
                near = sorted(((len(v), p) for p, v in votes.items() if words(p[0]) == words(q[0]) or nested(p[1], q[1])), reverse=True)[:2]
                rest.append((q, own, union, near))
    print(f"gold-пар {sum(map(len, gold.values()))}, найдено {len(hits)}, граница {len(boundary)}, раскол {len(split)}, остальное {len(rest)}")
    print("Голоса за пары, вложенные с gold:", direction)
    print("Граничные ошибки: gold (голосов) ← выбрано (голосов), вместе")
    for q, own, p, n, u in boundary:
        print(f"  {q} ({own}) ← {p} ({n}), {u}")
    print("Раскол голосов: ни один вариант не прошёл, вместе не меньше большинства")
    for x in split:
        print("  ", x)
    print("Остальные пропуски: gold, голосов, вместе с вложенными, похожие")
    for x in sorted(rest, key=lambda x: -x[2]):
        print("  ", x)
    shares = [(n / u, n, q, p) for q, own, u, (n, p), _ in hits if n]
    print(f"Верные пары: {len(hits)}; есть более длинный вариант у {len(shares)}; "
          + ", ".join(f"доля ≥{a}: {sum(s >= a for s, *_ in shares)}" for a in ALPHAS))
    for s, n, q, p in sorted(shares, key=lambda x: -x[0])[:15]:
        print(f"   {s:.2f} ({n}) {q} → {p}")
    print("   есть более короткий вариант у", sum(any(length(p) < length(q) for p in v) for q, *_, v in hits))
    # Калибровка: принятые пары, у которых верное упоминание известно (верные и граничные), по доле длинного варианта.
    for lo, hi in ((0.05, .2), (.2, .3), (.3, .4), (.4, .5)):
        good = sum(lo <= s < hi for s, *_ in shares)
        bad = sum(lo <= own / u < hi for _, own, _, _, u in boundary)
        print(f"   доля длинного варианта {lo}–{hi}: gold длинный в {bad} из {good + bad}")
    return {"hits": hits, "boundary": boundary, "split": split, "rest": rest}


# ---------- 3. Оценка ----------
def evaluate(preds: dict[str, dict], gold: dict, records: list[dict], t: int, official: bool) -> dict:
    out = {}
    for n, p in preds.items():
        shifted = e6.e5.loo_shifted(p, gold, t)
        q = e6.pair_quality(p, gold)
        for x in (p, shifted) if official and n in ("как есть", "A", "A+B, α без отзыва") else ():  # один вызов — около 9 с
            if abs(score(to_records(x, t), records, t, SCRIPT)["cF1"] - fast_cf1(x, gold)) > 1e-9:
                raise SystemExit("быстрая cF1 разошлась с официальной")
        out[n] = {**q, "cF1": fast_cf1(p, gold), "shifted": shifted, "cF1s": fast_cf1(shifted, gold)}
    return out


def select_without_own_review(names: list[str], preds: dict, gold: dict) -> tuple[dict, dict]:
    """Для каждого отзыва правило с лучшей cF1 (без сдвига) на остальных; при равенстве — первое в names."""
    counts = {n: review_counts(preds[n], gold) for n in names}
    reviews = list(dict.fromkeys(map(review_id, gold)))
    out, chosen = {}, {}
    for i, r in enumerate(reviews):
        def cf1(n):
            s = np.delete(counts[n], i, axis=0).sum(axis=0)
            return 2 * s[0] / (s[1] + s[2])
        best = max(names, key=lambda n: round(cf1(n), 12))
        chosen[best] = chosen.get(best, 0) + 1
        out |= {sid: preds[best][sid] for sid in gold if review_id(sid) == r}
    return out, chosen


def section_rules(answers: dict, gold: dict, records: dict) -> dict:
    """Печатает таблицы и возвращает {(подзадача, система): {правило: замеры}}; gain — прирост со сдвигом и его интервал."""
    results = {}
    print("\n=== 3. Правила на dev ===")
    print("Прирост к «как есть», п.п.: cF1 без сдвига и со сдвигом arousal (b без своего отзыва), 95% бутстрэп по отзывам")
    for t, systems in SYSTEMS.items():
        for name, models in systems.items():
            pool = as_pairs(models, answers)
            preds = {r: apply_rule(pool, *x) for r, x in RULES.items()}
            plain = preds["как есть"]
            preds["C"] = extend_left(plain, {r["ID"]: r["Text"] for r in records[t]})
            if t == 3:
                if any(len(p) != len(q) for p, q in zip(plain.values(), preds["C"].values())):
                    raise SystemExit("C не должно менять число пар")
                cat = with_category(plain, models, answers)
                c = {sid: [(q[0], x[1], *q[1:]) for x, q in zip(cat[sid], preds["C"][sid])] for sid in cat}
                preds = {r: with_category(p, models, answers) for r, p in preds.items() if r != "C"} | {"C": c}
            if name == "восемь":  # «как есть» обязано совпасть с системой 06
                split = {k: {m: answers[m] for m in models if m.endswith("t") == (k == 3)} for k in (2, 3)}
                same = e6.build_system(t, models, split, "pair")
                assert all(sorted(map(str, same[s])) == sorted(map(str, preds["как есть"][s])) for s in same)
            for label, options in (("B, α без отзыва", "B "), ("A+B, α без отзыва", "A+B ")):
                names = [r for r in RULES if r.startswith(options)][::-1]  # при равенстве больший α
                preds[label], chosen = select_without_own_review(names, preds, gold[t])
                if name == "восемь":
                    print(f"   [ST{t} {name}] {label}: выбраны {chosen}")
            res = evaluate(preds, gold[t], records[t], t, official=name == "восемь")
            base, results[t, name] = res["как есть"], res
            print(f"\nST{t}, {name} ({len(pool)} голосов)")
            for r, x in res.items():
                line = (f"  {r:18s} пары {x['matched']}/{x['predicted']}/{x['gold']} F1 {100 * x['F1']:.1f}  cF1 {100 * x['cF1']:.2f}"
                        f"  со сдвигом {100 * x['cF1s']:.2f}")
                if r != "как есть":
                    d0, d1 = (bootstrap_diff_counts(review_counts(a, gold[t]), review_counts(b, gold[t]))
                              for a, b in ((preds["как есть"], preds[r]), (base["shifted"], x["shifted"])))
                    x["gain"] = d1
                    line += "  | " + "; ".join(f"{100 * d['diff']:+.2f} [{100 * d['ci_low']:+.2f}; {100 * d['ci_high']:+.2f}]" for d in (d0, d1))
                print(line)
            # Сколько верных среди стольких же самых голосуемых пар, сколько выдаёт A: сравнение A с простым снижением порога.
            ranked = sorted(((len(v), p in {e6.pair(x) for x in g}) for sid, g in gold[t].items()
                             for p, v in collect(pool, sid).items()), key=lambda x: -x[0])[:res["A"]["predicted"]]
            print(f"  справка: {len(ranked)} пар с наибольшим числом голосов, без групп: верных {sum(x[1] for x in ranked)}, "
                  f"последняя набрала {ranked[-1][0]} голосов")
            if name == "восемь":
                changes(preds, gold[t], collect_all(pool))
    return results


def collect_all(pool: list[dict]) -> dict:
    return {sid: {p: len(v) for p, v in collect(pool, sid).items()} for sid in pool[0]}


def changes(preds: dict, gold: dict, votes: dict) -> None:
    print("  Что изменилось к «как есть» (+ стало верно, − стало неверно, · верность не изменилась):")
    for r in preds:
        if r == "как есть" or "без отзыва" in r:
            continue
        print(f"   {r}")
        for sid, g in gold.items():
            golds = {e6.pair(x) for x in g}
            old, new = ({e6.pair(x) for x in preds[n][sid]} for n in ("как есть", r))
            for p in sorted(new - old):
                src = [o for o in sorted(old - new) if related(o, p)]
                was, now = any(o in golds for o in src), p in golds
                mark = "+" if now and not was else "−" if was and not now or not src and not now else "·"
                print(f"     {mark} {sid} {[(o, votes[sid][o]) for o in src] or 'новая'} → {p} {votes[sid].get(p, 0)}")
            for o in sorted(old - new):
                if not any(related(o, p) for p in new - old):
                    print(f"     {'−' if o in golds else '+'} {sid} убрана {o}")


def load_dev() -> tuple[list[dict], dict, dict, dict]:
    """train, записи dev, gold dev и ответы моделей на dev."""
    train = load_gold(TRACK, 2, "rus", "restaurant", "train")
    records = {t: load_gold(TRACK, t, "rus", "restaurant", "dev") for t in (2, 3)}
    gold = {t: records_to_dict(r, t) for t, r in records.items()}
    answers: dict = {m: load_answers(f) for m, f in MODELS.items()}
    answers |= {(m, "pairs"): [e6.st3_as_pairs(a) if m.endswith("t") else a for a in answers[m]] for m in MODELS}
    return train, records, gold, answers


def main() -> None:
    train, records, gold, answers = load_dev()
    section_annotation(train, records[2])
    section_variants(as_pairs(list(MODELS), answers), gold[2])
    section_rules(answers, gold, records)


if __name__ == "__main__":
    main()
