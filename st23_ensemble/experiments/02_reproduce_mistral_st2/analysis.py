"""Анализ запуска эксперимента 02 без GPU: воспроизводит числа из report.md.

Запуск из корня репозитория: .venv/bin/python experiments/02_reproduce_mistral_st2/analysis.py
Пишет run_seed0/analysis.json и печатает таблицы. Всё, кроме основного замера, — диагностика на test, не для выбора.
"""
from __future__ import annotations

import difflib
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT, RUN = HERE.parents[1], HERE / "run_seed0"
sys.path.insert(0, str(ROOT / "src"))

from dimabsa.bootstrap import bootstrap_diff_counts, review_counts, review_weights  # noqa: E402
from dimabsa.data import load_gold, read_jsonl, records_to_dict  # noqa: E402
from dimabsa.evaluate import clip_va, fast_cf1, matched_pairs, score, to_records, va_quality  # noqa: E402
from dimabsa.voting import vote  # noqa: E402
from llm_sft.answers import request_seed  # noqa: E402
from llm_sft.parsing import clean_tuples, parse_answer  # noqa: E402

N, N_SUBSETS, N_BOOT, SEED = 15, 200, 10000, 2026
OFFICIAL, NCH = ROOT / "external/DimABSA2026", ROOT / "external/nchellwig-dimabsa"
SCRIPT = OFFICIAL / "evaluation_script/metrics_subtask_1_2_3.py"
MODELS = {"M": "unsloth_Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit", "G": "unsloth_gemma-3-27b-it-bnb-4bit"}
GOLD_REC = load_gold(OFFICIAL / "task-dataset/track_a", 2, "rus", "restaurant", "test")
GOLD, TEXT = records_to_dict(GOLD_REC, 2), {r["ID"]: r["Text"] for r in GOLD_REC}
pct = lambda x, d=2: f"{100 * x:.{d}f}"


# ---------- Загрузка и голосование ----------
def published(model: str, seed: int) -> list[dict]:
    base = NCH / f"results/results_test-train_dev/{seed}" / MODELS[model]
    out = [records_to_dict(read_jsonl(base / f"2_rus_restaurant_0_temp0.8_no_guidance_run{i}.jsonl"), 2) for i in range(N)]
    assert all(a.keys() == GOLD.keys() for a in out)
    return out


def load_raw() -> dict:
    with gzip.open(RUN / "raw_answers_test.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    out = {(r["id"], r["sample"]): r for r in rows}
    assert len(rows) == len(out) == len(GOLD) * N and out.keys() == {(s, k) for s in GOLD for k in range(N)}
    return out


def voted(answers: list[dict], threshold=None) -> dict:
    """Порог по умолчанию — большинство, регистр различается, как у авторов и в эксперименте 01."""
    return clip_va({s: vote([a[s] for a in answers], threshold, ignore_case=False) for s in GOLD})


# ---------- Метрики ----------
def summary(preds: dict) -> dict:
    off = score(to_records(preds, 2), GOLD_REC, 2, SCRIPT)
    assert abs(off["cF1"] - fast_cf1(preds, GOLD)) < 1e-9
    pairs = [m for s in GOLD for m in matched_pairs(preds[s], GOLD[s])]
    n_pred, n_gold = sum(map(len, preds.values())), sum(map(len, GOLD.values()))
    return {**off, "pair_precision": len(pairs) / n_pred, "pair_recall": len(pairs) / n_gold,
            "pair_F1": 2 * len(pairs) / (n_pred + n_gold), "mean_va_quality": float(np.mean([va_quality(p, g) for p, g in pairs])),
            "matched": len(pairs), "predicted": n_pred, "gold": n_gold}


def own_ci(preds) -> list[float]:
    """Интервал самой cF1; для списка предсказаний — их средней cF1, усреднение внутри каждой выборки отзывов."""
    vals = []
    for p in [preds] if isinstance(preds, dict) else preds:
        c = review_counts(p, GOLD)
        s = review_weights(len(c), N_BOOT, SEED) @ c
        vals.append(2 * s[:, 0] / (s[:, 1] + s[:, 2]))
    return np.quantile(np.mean(vals, axis=0), [0.025, 0.975]).tolist()


def diff(a, b) -> dict:
    """cF1(b) − cF1(a); списки предсказаний усредняются по вариантам внутри каждой выборки отзывов."""
    a, b = ([x] if isinstance(x, dict) else x for x in (a, b))
    r = bootstrap_diff_counts(np.stack([review_counts(p, GOLD) for p in a]), np.stack([review_counts(p, GOLD) for p in b]), N_BOOT, SEED)
    return {k: r[k] for k in ("diff", "ci_low", "ci_high")}


def show(d: dict) -> str:
    return f"{100 * d['diff']:+.2f} [{100 * d['ci_low']:+.2f}; {100 * d['ci_high']:+.2f}]"


# ---------- 1. Запуск ----------
def run_check() -> dict:
    meta = json.loads((RUN / "train_meta.json").read_text(encoding="utf-8"))
    cfg = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    h = meta["history"]
    loss, norm = np.array([x["loss"] for x in h]), np.array([x["grad_norm"] for x in h])
    assert [x["step"] for x in h] == list(range(1, 406))
    diffs = {k: (v, cfg[k]) for k, v in meta["identity"].items() if k in cfg and cfg[k] != v}
    log = (RUN / "logs/train_20261208_185009.log").read_text(encoding="utf-8")
    gen = (RUN / "logs/generate_20261208_225236.log").read_text(encoding="utf-8")
    lr = [2e-4 * (i / 5 if i < 5 else (405 - i) / 400) for i in range(405)]
    return {
        "steps": len(h), "config_mismatch": diffs, "lr_max_abs_error": float(max(abs(a - x["lr"]) for a, x in zip(lr, h))),
        "loss_by_epoch": [round(float(loss[i:i + 81].mean()), 4) for i in range(0, 405, 81)],
        "loss_sd_by_epoch": [round(float(loss[i:i + 81].std()), 4) for i in range(0, 405, 81)],
        "loss_max_after_step_10": [float(loss[10:].max()), int(loss[10:].argmax()) + 11],
        "grad_norm_max_after_step_10": [float(norm[10:].max()), int(norm[10:].argmax()) + 11],
        "resumed": "Продолжаю с шага" in log, "oom": "Не хватило видеопамяти" in log,
        "http_423_lines": log.count("HTTP 423"), "checkpoints_uploaded": re.findall(r"Чекпойнт (step-\d+) загружен .* за ([\d.]+) мин", log),
        "train_minutes": meta["seconds_this_session"] / 60, "seconds_per_step": meta["seconds_this_session"] / 405,
        "peak_memory_gib": meta["peak_memory_gib"], "generation_chunk_seconds": [int(x) for x in re.findall(r"порция за (\d+) с", gen)],
        "generation_minutes": float(re.search(r"закончена за ([\d.]+) мин", gen)[1])}


# ---------- 2. Ответы ----------
def parse_all(raw: dict) -> tuple[list[dict], dict]:
    answers, dropped = [{} for _ in range(N)], {}
    for (s, k), r in raw.items():
        assert r["seed"] == request_seed(0, "test", s, k)
        found, rejected = parse_answer(r["text"], 2)
        answers[k][s], d = clean_tuples(found, TEXT[s])
        dropped[s, k] = rejected + d
    saved = {(r["id"], r["sample"]): r for r in read_jsonl(RUN / "parsed_answers_test.jsonl")}
    assert all([list(t) for t in answers[k][s]] == saved[s, k]["tuples"] and len(dropped[s, k]) == len(saved[s, k]["dropped"]) for s, k in raw)
    return answers, dropped


def agreement(answers: list[dict]) -> dict:
    """Насколько похожи ответы на одно предложение по набору пар (без VA)."""
    f1, distinct = [], []
    for s in GOLD:
        keys = [frozenset(t[:2] for t in a[s]) for a in answers]
        distinct.append(len(set(keys)))
        f1 += [2 * len(x & y) / (len(x) + len(y)) if x or y else 1.0 for x, y in combinations(keys, 2)]
    return {"distinct_pair_sets": float(np.mean(distinct)), "pairwise_F1": float(np.mean(f1)),
            "all_same_share": float(np.mean(np.array(distinct) == 1))}


def answer_stats(raw: dict, answers: list[dict], dropped: dict) -> dict:
    reasons = Counter(d["reason"] for ds in dropped.values() for d in ds)
    kept = sum(len(v) for a in answers for v in a.values())
    empty = [(s, k) for s, k in raw if not answers[k][s]]
    texts = defaultdict(set)
    for (s, k), r in raw.items():
        texts[s].add(r["text"])
    tokens = np.array([r["n_tokens"] for r in raw.values()])
    bad = [(s, d) for (s, _), ds in dropped.items() for d in ds if d["reason"] == "not_in_text"]
    low = lambda s: TEXT[s].lower()
    which = Counter(tuple(x.lower() in low(s) for x in (d["tuple"][0], d["tuple"][-3])) for s, d in bad)
    return {
        "answers": len(raw), "finish_reasons": Counter(r["finish_reason"] for r in raw.values()),
        "literal_empty_list": sum(r["text"].strip() == "[]" for r in raw.values()), "answers_without_tuples": len(empty),
        "empty_because_all_dropped": sum(bool(dropped[k]) for k in empty),
        "unclosed": sum(not r["text"].strip().endswith("]") for r in raw.values()),
        "answers_with_drop": sum(bool(d) for d in dropped.values()), "tuples_kept": kept, "dropped": dict(reasons),
        "not_in_text_share": reasons["not_in_text"] / (kept + sum(reasons.values())),
        "not_in_text_sentences": len({s for s, _ in bad}),
        "not_in_text_which": {"только мнение": which[True, False], "только аспект": which[False, True], "оба": which[False, False]},
        "tokens_mean": float(tokens.mean()), "tokens_max": int(tokens.max()), "tokens_total": int(tokens.sum()),
        "distinct_texts": float(np.mean([len(v) for v in texts.values()]))}


def subsets(answers: list[dict]) -> dict:
    """cF1 при k ответах, порог — большинство. k=1 — среднее по 15 ответам, 5 и 10 — по случайным подвыборкам."""
    rng, out = np.random.default_rng(SEED), {}
    for k in (1, 5, 10, 15):
        picks = [[i] for i in range(N)] if k == 1 else [range(N)] if k == N else [rng.choice(N, k, replace=False) for _ in range(N_SUBSETS)]
        vals = [fast_cf1(voted([answers[i] for i in p]), GOLD) for p in picks]
        out[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                  "min": float(min(vals)), "max": float(max(vals))}
    return out


# ---------- 3. Починка цитат ----------
EDGE = " \t\n.,;:!?…«»\"'()[]-–—"


def repair_quote(q: str, text: str) -> tuple[str | None, str]:
    """Порядок из файла направления: точно, без регистра, обрезка краёв, ближайший фрагмент из целых слов (от 0.85)."""
    low = text.lower()
    if q.lower() in low:
        return q, "ok"
    s = q.strip(EDGE)
    if s and s.lower() in low:
        return s, "trim"
    words, best = [(m.start(), m.end()) for m in re.finditer(r"\w+", text)], (0.0, None)
    n = len(re.findall(r"\w+", q))
    for i in range(len(words)):
        for j in range(i + max(0, n - 3), min(len(words), i + n + 3)):
            cand = text[words[i][0]:words[j][1]]
            m = difflib.SequenceMatcher(None, q.lower(), cand.lower(), autojunk=False)
            if m.real_quick_ratio() > best[0] and m.quick_ratio() > best[0] and m.ratio() > best[0]:
                best = (m.ratio(), cand)
    return (best[1], "fuzzy") if best[0] >= 0.85 else (None, "lost")


def repair(answers: list[dict], dropped: dict) -> dict:
    how, cache = Counter(), {}
    fixed = [{s: list(v) for s, v in a.items()} for a in answers]
    near_gold = defaultdict(set)  # верхняя граница: номера ответов, где удалённый кортеж похож на пару из gold
    for (s, k), ds in dropped.items():
        for d in (d for d in ds if d["reason"] == "not_in_text"):
            asp, op = d["tuple"][0].replace("\\'", "'"), d["tuple"][-3].replace("\\'", "'")
            for g in GOLD[s]:
                if all(difflib.SequenceMatcher(None, x.lower(), y.lower(), autojunk=False).ratio() >= 0.85 for x, y in ((asp, g[0]), (op, g[1]))):
                    near_gold[s, g[0].lower(), g[1].lower()].add(k)
            parts = [cache.setdefault((s, q), repair_quote(q, TEXT[s])) for q in (asp, op)]
            kinds = {p[1] for p in parts}
            how["lost" if "lost" in kinds else "fuzzy" if "fuzzy" in kinds else "trim"] += 1
            if "lost" not in kinds:
                t = (parts[0][0], parts[1][0], *(min(9.0, max(1.0, float(x))) for x in d["tuple"][-2:]))
                if t[:2] not in {x[:2] for x in fixed[k][s]}:
                    fixed[k][s].append(t)
    base, new = voted(answers), voted(fixed)
    changed = sum({t[:2] for t in base[s]} != {t[:2] for t in new[s]} for s in GOLD)
    reachable = 0
    for s in GOLD:
        have = {tuple(x.lower() for x in t[:2]) for t in base[s]}
        for key in {tuple(x.lower() for x in g[:2]) for g in GOLD[s]} - have:
            own = {k for k in range(N) if key in {tuple(x.lower() for x in t[:2]) for t in answers[k][s]}}
            reachable += len(own | near_gold[(s, *key)]) >= 8
    b, f = summary(base), summary(new)
    ceiling = 2 * (b["TP"] + reachable * b["mean_va_quality"]) / (b["predicted"] + b["gold"] + reachable)
    return {"how": dict(how), "sentences_changed": changed, "cF1_before": b["cF1"], "cF1_after": f["cF1"],
            "predicted": [b["predicted"], f["predicted"]], "matched": [b["matched"], f["matched"]],
            "diff": diff(base, new), "gold_pairs_reachable_by_ideal_repair": reachable, "cF1_ideal_repair": ceiling}


# ---------- 4. Ошибки ----------
def related(x: str, y: str) -> bool:
    """Фрагменты пересекаются: одна строка внутри другой или есть общее слово (позиций в данных нет)."""
    x, y = x.lower(), y.lower()
    return x in y or y in x or bool(set(re.findall(r"\w{3,}", x)) & set(re.findall(r"\w{3,}", y)))


KINDS = ("граница мнения", "граница аспекта", "границы обоих", "тот же аспект, другое мнение", "то же мнение, другой аспект")


def kind(p, g) -> str | None:
    (pa, po), (ga, go) = [x.lower() for x in p[:2]], [x.lower() for x in g[:2]]
    a, o = (2 if pa == ga else 1 if related(pa, ga) else 0), (2 if po == go else 1 if related(po, go) else 0)
    return {(2, 1): KINDS[0], (1, 2): KINDS[1], (1, 1): KINDS[2], (2, 0): KINDS[3], (0, 2): KINDS[4]}.get((a, o))


def errors(preds: dict) -> dict:
    """Непопавшие предсказания и gold сопоставляются один к одному, сначала самые близкие виды ошибок."""
    count, gain, left_p, left_g, matched_q = Counter(), defaultdict(float), 0, 0, []
    n = sum(map(len, preds.values())) + sum(map(len, GOLD.values()))
    for s in GOLD:
        m = matched_pairs(preds[s], GOLD[s])
        matched_q += [va_quality(*x) for x in m]
        ps = [p for p in preds[s] if not any(p is x for x, _ in m)]
        gs = [g for g in GOLD[s] if not any(g is y for _, y in m)]
        for name in KINDS:
            for g in list(gs):
                cands = [p for p in ps if kind(p, g) == name]
                if cands:
                    p = max(cands, key=lambda p: sum(difflib.SequenceMatcher(None, p[i].lower(), g[i].lower()).ratio() for i in (0, 1)))
                    count[name] += 1
                    gain[name] += va_quality(p, g)
                    ps = [x for x in ps if x is not p]
                    gs = [x for x in gs if x is not g]
        left_p, left_g = left_p + len(ps), left_g + len(gs)
    tp, q = sum(matched_q), float(np.mean(matched_q))
    base = 2 * tp / n
    fix = {k: 2 * (tp + gain[k]) / n - base for k in KINDS}
    fix["пропущенные пары"] = 2 * (tp + left_g * q) / (n + left_g) - base
    fix["лишние пары"] = 2 * tp / (n - left_p) - base
    fix["VA у совпавших пар"] = 2 * len(matched_q) / n - base
    return {"count": {**{k: count[k] for k in KINDS}, "пропущенные пары": left_g, "лишние пары": left_p, "VA у совпавших пар": len(matched_q)},
            "cF1_gain_if_fixed": fix}


def va_errors(preds_list: list[dict]) -> dict:
    """Ошибка = предсказание − gold на совпавших парах; несколько сидов инференса сложены вместе."""
    out = {}
    for name, cond in (("все", lambda g: True), ("valence ≥ 5", lambda g: g[-2] >= 5), ("valence < 5", lambda g: g[-2] < 5)):
        e = np.array([(p[-2] - g[-2], p[-1] - g[-1], va_quality(p, g)) for preds in preds_list for s in GOLD
                      for p, g in matched_pairs(preds[s], GOLD[s]) if cond(g)])
        out[name] = {"pairs": len(e) / len(preds_list), "V_bias": float(e[:, 0].mean()), "V_mae": float(abs(e[:, 0]).mean()),
                     "A_bias": float(e[:, 1].mean()), "A_mae": float(abs(e[:, 1]).mean()), "quality": float(e[:, 2].mean())}
    return out


def main() -> None:
    res = {"run": run_check()}
    raw = load_raw()
    ours, dropped = parse_all(raw)
    pm, pg = [published("M", s) for s in range(5)], published("G", 0)
    p_ours, p_pub, p_gem = voted(ours), [voted(a) for a in pm], voted(pg)

    saved = read_jsonl(RUN / "predictions_test.jsonl")
    assert to_records(p_ours, 2) == saved, "предсказания из архива не повторились"
    official = json.loads((RUN / "metrics.json").read_text(encoding="utf-8"))["splits"]["test"]["official"]
    recomputed = score(saved, GOLD_REC, 2, SCRIPT)
    assert all(abs(official[k] - recomputed[k]) < 1e-12 for k in official), "metrics.json не повторился"

    pub = [summary(p) for p in p_pub]
    res["metric"] = {"ours": summary(p_ours), "ours_ci": own_ci(p_ours), "published_mean_ci": own_ci(p_pub), "published_per_seed": pub,
                     "ours_ignore_case_cF1": fast_cf1(clip_va({s: vote([a[s] for a in ours]) for s in GOLD}), GOLD),
                     "published_mean": {k: float(np.mean([x[k] for x in pub])) for k in pub[0]},
                     "ours_minus_published": diff(p_pub, p_ours),
                     "ours_minus_published_per_seed": [diff(p, p_ours) for p in p_pub]}
    res["answers"] = {"ours": answer_stats(raw, ours, dropped), "agreement_ours": agreement(ours), "agreement_published_seed0": agreement(pm[0]),
                      "subsets_ours": subsets(ours), "subsets_published_seed0": subsets(pm[0])}
    res["repair"] = repair(ours, dropped)
    res["errors"] = {"ours": errors(p_ours), "published_seed0": errors(p_pub[0])}
    res["va"] = {"ours": va_errors([p_ours]), "published": va_errors(p_pub)}
    mixes = {"наши 15M + опубл. 15G (сид 0)": voted(ours + pg, 16), "опубл. 15M + опубл. 15G (сид 0)": voted(pm[0] + pg, 16),
             "наши 15M + опубл. 15M (сид 0)": voted(ours + pm[0], 16)}
    res["mixes"] = {k: {**summary(p), "ci": own_ci(p), "minus_ours": diff(p_ours, p), "minus_published_M_seed0": diff(p_pub[0], p),
                        "minus_published_G_seed0": diff(p_gem, p)} for k, p in mixes.items()}
    a, b, c = mixes.values()
    res["mix_diffs"] = {"наши M+G − опубл. M+G": diff(b, a), "наши M+G − (наши M + опубл. M)": diff(c, a), "опубл. M+G − (наши M + опубл. M)": diff(c, b)}
    # Насколько два обучения Mistral согласны между собой и с Gemma: F1 пар после голосования
    def overlap(x, y):
        i = sum(len({tuple(q.lower() for q in t[:2]) for t in x[s]} & {tuple(q.lower() for q in t[:2]) for t in y[s]}) for s in GOLD)
        return 2 * i / (sum(map(len, x.values())) + sum(map(len, y.values())))
    res["overlap_F1"] = {"наши M / опубл. M, сид 0": overlap(p_ours, p_pub[0]), "опубл. M, сид 0 / сид 1": overlap(p_pub[0], p_pub[1]),
                         "наши M / опубл. G": overlap(p_ours, p_gem), "опубл. M / опубл. G": overlap(p_pub[0], p_gem)}
    (RUN / "analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    report(res)


def report(r: dict) -> None:
    print("RUN", json.dumps(r["run"], ensure_ascii=False))
    m = r["metric"]
    keys = ("cF1", "cPrecision", "cRecall", "pair_F1", "pair_precision", "pair_recall", "mean_va_quality")
    print("\n| | " + " | ".join(keys) + " | matched | predicted |\n" + "|---" * 10 + "|")
    for name, x in [("наши", m["ours"]), ("опубл., среднее", m["published_mean"])] + [(f"опубл., сид {i}", x) for i, x in enumerate(m["published_per_seed"])]:
        print(f"| {name} | " + " | ".join(pct(x[k]) for k in keys) + f" | {x['matched']:.1f} | {x['predicted']:.1f} |")
    print("CI наших", [pct(x) for x in m["ours_ci"]], "| наши − опубл. среднее", show(m["ours_minus_published"]),
          "| по сидам", "; ".join(map(show, m["ours_minus_published_per_seed"])))
    print("наши, голосование без учёта регистра:", pct(m["ours_ignore_case_cF1"]))
    a = r["answers"]
    print("\nОТВЕТЫ", json.dumps(a["ours"], ensure_ascii=False))
    print("согласие наших", a["agreement_ours"], "\nсогласие опубл.", a["agreement_published_seed0"])
    for n in ("subsets_ours", "subsets_published_seed0"):
        print(n, {k: f"{pct(v['mean'])} ± {pct(v['sd'])} ({pct(v['min'])}–{pct(v['max'])})" for k, v in a[n].items()})
    print("\nПОЧИНКА", json.dumps(r["repair"], ensure_ascii=False), show(r["repair"]["diff"]))
    print("\nОШИБКИ: вид | наши, шт. | прирост | опубл., шт. | прирост")
    o, p = r["errors"]["ours"], r["errors"]["published_seed0"]
    for k in o["count"]:
        print(f"| {k} | {o['count'][k]} | +{pct(o['cF1_gain_if_fixed'][k])} | {p['count'][k]} | +{pct(p['cF1_gain_if_fixed'][k])} |")
    print("\nVA")
    for who, d in r["va"].items():
        for k, v in d.items():
            print(f"| {who} | {k} | {v['pairs']:.1f} | {v['V_bias']:+.3f} | {v['V_mae']:.3f} | {v['A_bias']:+.3f} | {v['A_mae']:.3f} | {pct(v['quality'])} |")
    print("\nСМЕСИ")
    for k, v in r["mixes"].items():
        print(f"| {k} | {pct(v['cF1'])} [{pct(v['ci'][0])}; {pct(v['ci'][1])}] | {pct(v['cPrecision'])} | {pct(v['cRecall'])} | {v['predicted']} | "
              f"к нашим {show(v['minus_ours'])} | к опубл. M {show(v['minus_published_M_seed0'])} | к опубл. G {show(v['minus_published_G_seed0'])}")
    print({k: show(v) for k, v in r["mix_diffs"].items()}, "\n", {k: pct(v) for k, v in r["overlap_F1"].items()})


if __name__ == "__main__":
    main()
