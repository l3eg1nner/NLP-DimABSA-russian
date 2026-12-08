"""Эксперимент 01: воспроизведение, сдвиг arousal и смесь двух LLM на опубликованных ответах nchellwig."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dimabsa.bootstrap import (bootstrap_diff_counts, cf1_from_counts, review_counts,  # noqa: E402
                               review_weights)
from dimabsa.data import load_gold, read_jsonl, records_to_dict, review_id, write_jsonl  # noqa: E402
from dimabsa.evaluate import (D_MAX, clip_va, fast_cf1, matched_pairs, score, to_records,  # noqa: E402
                              va_quality)
from dimabsa.shift import (apply_arousal_shift, bootstrap_arousal_shift,  # noqa: E402
                           estimate_arousal_shift)
from dimabsa.voting import vote  # noqa: E402


def check_commit(path: Path, expected: str) -> str:
    commit = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    if not commit.startswith(expected):
        raise SystemExit(f"{path}: коммит {commit[:8]}, ожидался {expected}")
    return commit


class Experiment:
    def __init__(self, cfg: dict, out: Path):
        self.cfg, self.out = cfg, out
        self.official = ROOT / cfg["official_repo"]
        self.nch = ROOT / cfg["nchellwig_repo"]
        self.script = self.official / "evaluation_script" / "metrics_subtask_1_2_3.py"
        self.gold_records = {
            (t, s): load_gold(self.official / "task-dataset" / "track_a", t, cfg["lang"], cfg["domain"], s)
            for t in cfg["subtasks"] for s in ("dev", "test")}
        self.gold = {k: records_to_dict(r, k[0]) for k, r in self.gold_records.items()}

    def split_dir(self, split: str, seed: int) -> str:
        return "dev-train" if split == "dev" else f"test-train_dev/{seed}"

    def answers(self, model: str, t: int, split: str, seed: int) -> list[dict[str, list[tuple]]]:
        """Ответы модели по порядку номеров; у каждого должны быть ровно те же ID, что в gold."""
        c = self.cfg
        base = self.nch / "results" / f"results_{self.split_dir(split, seed)}" / c["models"][model]
        out = []
        for i in range(c["n_answers"]):
            path = base / f"{t}_{c['lang']}_{c['domain']}_{c['answer_suffix']}_run{i}.jsonl"
            d = records_to_dict(read_jsonl(path), t)
            if d.keys() != self.gold[t, split].keys():
                raise SystemExit(f"ID не совпадают с gold: {path}")
            out.append(d)
        return out

    def voted(self, answers, t: int, split: str, **kw) -> dict[str, list[tuple]]:
        """Голосование и обрезка VA, одинаковые для всех вариантов. Регистр различается, как у авторов."""
        kw = {"ignore_case": False, **kw}
        return clip_va({sid: vote([a[sid] for a in answers], **kw) for sid in self.gold[t, split]})

    def official_score(self, preds, t: int, split: str) -> dict:
        res = score(to_records(preds, t), self.gold_records[t, split], t, self.script)
        if abs(res["cF1"] - fast_cf1(preds, self.gold[t, split])) > 1e-9:
            raise SystemExit("Быстрая cF1 разошлась с официальной")
        return res

    def published_diff(self, preds, model: str, t: int, split: str, seed: int, n: int) -> int:
        """Сколько предложений отличается от файла, который авторы получили своим голосованием."""
        c = self.cfg
        path = (self.nch / "exported_predictions" / self.split_dir(split, seed) / c["models"][model]
                / str(n) / "sc_no_guided" / f"subtask_{t}" / f"pred_{c['lang']}_{c['domain']}.jsonl")
        published = records_to_dict(read_jsonl(path), t)
        ours = records_to_dict(to_records(preds, t), t)
        return sum(sorted(ours[s]) != sorted(published.get(s, [])) for s in ours.keys() | published.keys())

    def save(self, name: str, preds, t: int) -> None:
        write_jsonl(self.out / "predictions" / f"{name}.jsonl", to_records(preds, t))

    # --- шаг 1 ---
    def reproduce(self, t: int, answers: dict) -> tuple[dict, dict]:
        """Голосование всеми ответами. Возвращает метрики и сами предсказания."""
        c, res, preds = self.cfg, {}, {}
        n, n10 = c["n_answers"], c["n_answers_submission"]
        variants = [("mistral", n), ("gemma", n), ("gemma", n10)]
        for model, k in variants:
            rows = []
            for seed in c["inference_seeds"]:
                a = answers[model, seed]
                kw = {"threshold": c["threshold"]} if k == n else {}
                p = self.voted(a[:k], t, "test", **kw)
                # Считали бы повторы внутри ответа отдельными голосами, как код авторов?
                p_rep = self.voted(a[:k], t, "test", one_vote_per_sample=False, **kw)
                p_case = self.voted(a[:k], t, "test", ignore_case=True, **kw)
                s = self.official_score(p, t, "test")
                rows.append({
                    "seed": seed, "cF1": s["cF1"], "cPrecision": s["cPrecision"], "cRecall": s["cRecall"],
                    "sentences_differ_from_published": self.published_diff(p, model, t, "test", seed, k),
                    "sentences_differ_if_repeats_vote": sum(p[i] != p_rep[i] for i in p),
                    "cF1_ignore_case": fast_cf1(p_case, self.gold[t, "test"])})
                if k == n:
                    preds[model, seed] = p
                    self.save(f"test_st{t}_{model}_seed{seed}", p, t)
            f1 = [r["cF1"] for r in rows]
            res[f"test_{model}_{k}"] = {"per_seed": rows, "mean": float(np.mean(f1)),
                                        "std_between_seeds": float(np.std(f1, ddof=1))}
        return res, preds

    # --- шаг 2 ---
    def shift(self, t: int, preds_test: dict) -> dict:
        c = self.cfg
        boot = {"n_boot": c["n_boot"], "seed": c["bootstrap_seed"]}
        dev = self.voted(self.answers("gemma", t, "dev", 0), t, "dev", threshold=c["threshold"])
        self.save(f"dev_st{t}_gemma", dev, t)
        est = estimate_arousal_shift(dev, self.gold[t, "dev"], t, **boot)
        dev_score = self.official_score(dev, t, "dev")

        gold = self.gold[t, "test"]
        before = [preds_test["gemma", s] for s in c["inference_seeds"]]
        after = [apply_arousal_shift(p, est["b"]) for p in before]
        rows = []
        for seed, p, q in zip(c["inference_seeds"], before, after):
            rows.append({"seed": seed, "before": self.official_score(p, t, "test")["cF1"],
                         "after": self.official_score(q, t, "test")["cF1"],
                         "gain": bootstrap_diff_counts(review_counts(p, gold), review_counts(q, gold), **boot)})
        self.save(f"test_st{t}_gemma_shifted_seed{c['inference_seeds'][0]}", after[0], t)
        b_boot = bootstrap_arousal_shift(dev, self.gold[t, "dev"], t, **boot)
        joint = np.stack([self.joint_gain(p, gold, b_boot) for p in before])
        for row, x in zip(rows, joint):
            row["joint_ci"] = interval(x)
        gain = bootstrap_diff_counts(np.stack([review_counts(p, gold) for p in before]),
                                     np.stack([review_counts(p, gold) for p in after]), **boot)
        return {
            "dev": {"cF1": dev_score["cF1"],
                    "sentences_differ_from_published":
                        self.published_diff(dev, "gemma", t, "dev", 0, c["n_answers"])},
            "estimate": {**est, "ratio_to_se": abs(est["b"]) / est["se"] if est["se"] > 0 else None,
                         "rule_passed": abs(est["b"]) > c["shift_min_se_ratio"] * est["se"]},
            "per_seed": rows, "gain_mean_over_seeds": gain, "joint_ci_mean_over_seeds": interval(joint.mean(axis=0)),
            "polarity_dev_before": {n: self.polarity([dev], [dev], self.gold[t, "dev"], f)
                                    for n, f in POLARITY.items()},
            "polarity_test": {n: self.polarity(before, after, gold, f) for n, f in POLARITY.items()},
        }

    def joint_gain(self, pred: dict, gold: dict, b_boot: np.ndarray) -> np.ndarray:
        """Прирост cF1 от сдвига, когда в каждой выборке заново берутся и отзывы dev (своя b), и отзывы test."""
        counts = review_counts(pred, gold)
        # Сид другой, чем у выборок dev: иначе два ресэмплинга не были бы независимы.
        w = review_weights(len(counts), len(b_boot), self.cfg["bootstrap_seed"] + 1)
        index: dict[str, int] = {}
        pairs = []
        for sid, g in gold.items():
            i = index.setdefault(review_id(sid), len(index))
            pairs += [(i, p[-2], p[-1], q[-2], q[-1]) for p, q in matched_pairs(pred[sid], g)]
        rev, v, a, gold_v, gold_a = np.array(pairs).T
        rev, v = rev.astype(int), np.round(v, 2)
        gain = np.empty(len(b_boot))
        for i in range(0, len(b_boot), 500):
            sl = slice(i, i + 500)
            shifted = np.round(np.clip(a - b_boot[sl, None], 1, 9), 2)
            quality = np.maximum(0, 1 - np.hypot(v - gold_v, shifted - gold_a) / D_MAX)
            tp = (w[sl][:, rev] * quality).sum(axis=1)
            gain[sl] = 2 * (tp - w[sl] @ counts[:, 0]) / np.maximum(w[sl] @ (counts[:, 1] + counts[:, 2]), 1)
        return gain

    def polarity(self, before: list, after: list, gold: dict, keep) -> dict:
        """Качество VA на совпавших парах до и после. Пары всех сидов инференса усредняются вместе,
        интервал — по отзывам, так что повторы между сидами его не сужают."""
        index: dict[str, int] = {}
        for sid in gold:
            index.setdefault(review_id(sid), len(index))
        arr = np.zeros((len(index), 5))  # пары, качество до, после, ошибка arousal до, после
        for p, q in zip(before, after):
            for sid, g in gold.items():
                row = arr[index[review_id(sid)]]
                for (x, gx), (y, gy) in zip(matched_pairs(p[sid], g), matched_pairs(q[sid], g)):
                    if keep(gx[-2]):
                        row += (1, va_quality(x, gx), va_quality(y, gy), x[-1] - gx[-1], y[-1] - gy[-1])
        total = arr.sum(axis=0)
        if total[0] == 0:
            raise SystemExit("Нет совпавших пар выбранной полярности: качество VA не определено")
        w = review_weights(len(arr), self.cfg["n_boot"], self.cfg["bootstrap_seed"]) @ arr
        w = w[w[:, 0] > 0]
        lo, hi = np.quantile((w[:, 2] - w[:, 1]) / w[:, 0], [0.025, 0.975])
        m = total[1:] / total[0]
        return {"pairs_per_seed": total[0] / len(before), "quality_before": m[0], "quality_after": m[1],
                "quality_diff": m[1] - m[0], "ci_low": float(lo), "ci_high": float(hi),
                "arousal_error_before": m[2], "arousal_error_after": m[3]}

    # --- шаг 3 ---
    def mix(self, t: int, answers: dict, preds_test: dict) -> dict:
        c = self.cfg
        gold = self.gold[t, "test"]
        single = {m: np.stack([review_counts(preds_test[m, s], gold) for s in c["inference_seeds"]])
                  for m in c["models"]}
        res = {}
        for mi, (name, sizes) in enumerate(c["mixes"].items()):
            counts = []  # (сиды, выборки, отзывы, 3)
            for seed in c["inference_seeds"]:
                rng = np.random.default_rng([c["subset_seed"], t, mi, seed])
                per_seed = []
                for _ in range(c["n_subsets"]):
                    chosen = [answers[m, seed][i] for m, k in sizes.items()
                              for i in rng.choice(c["n_answers"], size=k, replace=False)]
                    per_seed.append(review_counts(self.voted(chosen, t, "test", threshold=c["threshold"]), gold))
                counts.append(per_seed)
                print(f"  ST{t} {name}, сид инференса {seed}: готово", flush=True)
            counts = np.array(counts)
            f1 = cf1_from_counts(counts)
            flat = counts.reshape(-1, *counts.shape[2:])
            breakdown = {"mix": breakdown_of(flat), **{m: breakdown_of(single[m]) for m in single}}
            boot = {"n_boot": c["n_boot"], "seed": c["bootstrap_seed"]}
            res[name] = {
                "mean": float(f1.mean()), "breakdown": breakdown,
                "std_between_subsets": float(f1.std(axis=1, ddof=1).mean()),
                "p05": float(np.quantile(f1, 0.05)), "p95": float(np.quantile(f1, 0.95)),
                "per_seed": [{"seed": s, "mean": float(x.mean()), "std": float(x.std(ddof=1)),
                              **{f"single_{m}": float(cf1_from_counts(single[m][i])) for m in single}}
                             for i, (s, x) in enumerate(zip(c["inference_seeds"], f1))],
                **{f"vs_{m}": {**bootstrap_diff_counts(single[m], flat, **boot),
                               "share_subsets_better": float((f1 > cf1_from_counts(single[m])[:, None]).mean())}
                   for m in single}}
        return res

    def mix_full(self, t: int, answers: dict, preds_test: dict) -> dict:
        """Все ответы обеих моделей с одного сида инференса, случайных выборок нет."""
        c, mix = self.cfg, self.cfg["mix_full"]
        gold = self.gold[t, "test"]
        boot = {"n_boot": c["n_boot"], "seed": c["bootstrap_seed"]}
        counts, rows = [], []
        for seed in c["inference_seeds"]:
            pool = [a for m, k in mix["sizes"].items() for a in answers[m, seed][:k]]
            p = self.voted(pool, t, "test", threshold=mix["threshold"])
            rows.append({"seed": seed, "cF1": self.official_score(p, t, "test")["cF1"]})
            counts.append(review_counts(p, gold))
            if seed == c["inference_seeds"][0]:
                self.save(f"test_st{t}_mix_{mix['name']}_thr{mix['threshold']}_seed{seed}", p, t)
        counts = np.stack(counts)
        w = review_weights(counts.shape[1], c["n_boot"], c["bootstrap_seed"])
        own = np.mean([2 * (w @ x[:, 0]) / np.maximum(w @ (x[:, 1] + x[:, 2]), 1) for x in counts], axis=0)
        return {"per_seed": rows, "mean": float(np.mean([r["cF1"] for r in rows])),
                "std_between_seeds": float(np.std([r["cF1"] for r in rows], ddof=1)),
                "cF1_ci": interval(own), "breakdown": breakdown_of(counts),
                **{f"vs_{m}": bootstrap_diff_counts(
                    np.stack([review_counts(preds_test[m, s], gold) for s in c["inference_seeds"]]), counts, **boot)
                   for m in c["models"]}}


def interval(x: np.ndarray) -> dict:
    lo, hi = np.quantile(x, [0.025, 0.975])
    return {"ci_low": float(lo), "ci_high": float(hi)}


def breakdown_of(counts: np.ndarray) -> dict:
    """Средние по вариантам cPrecision, cRecall и число предсказаний; вход (варианты, отзывы, 3)."""
    tp, n_pred, n_gold = counts.sum(axis=1).T
    return {"cPrecision": float((tp / np.maximum(n_pred, 1)).mean()), "cRecall": float((tp / n_gold).mean()),
            "n_pred": float(n_pred.mean())}


POLARITY = {"positive": lambda v: v >= 5, "negative": lambda v: v < 5, "all": lambda v: True}


# --- отчёт ---

def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def ci(r: dict) -> str:
    return f"{100 * r['diff']:+.2f} [{100 * r['ci_low']:+.2f}; {100 * r['ci_high']:+.2f}]"


def bounds(r: dict, sign: str = "+") -> str:
    return f"[{100 * r['ci_low']:{sign}.2f}; {100 * r['ci_high']:{sign}.2f}]"


def verdict(r: dict) -> str:
    if r["ci_low"] > 0:
        return "выше нуля"
    return "ниже нуля" if r["ci_high"] < 0 else "включает ноль"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def load_diagnostics() -> dict:
    """Числа критика из diagnostics/*.json; их пишут скрипты той же папки."""
    d = HERE / "diagnostics"
    missing = [n for n in ("a2", "a3", "a5") if not (d / f"{n}.json").is_file()]
    if missing:
        raise SystemExit(f"Нет {missing} в {d}: сначала запустите скрипты, см. diagnostics/README.md")
    return {n: json.loads((d / f"{n}.json").read_text(encoding="utf-8")) for n in ("a2", "a3", "a5")}


def diagnostics_section(d: dict, sts: list[str], cfg: dict) -> list[str]:
    """Значения в JSON критика уже в процентах."""
    k = cfg["shift_min_se_ratio"]
    L = ["## Диагностика критика (на test, не для выбора параметров)", "",
         "Независимый расчёт на тех же опубликованных ответах: `diagnostics/`, свой код без `src/dimabsa`. "
         "Все числа ниже, кроме `b` и её SE, посмотрены на test. Выбирать по ним параметры нельзя.", "",
         "### Одна Mistral при разных порогах", "",
         "rus, 15 ответов, среднее по сидам инференса "
         + ", ".join(map(str, d["a2"][sts[0]]["seeds"])) + " (в шаге 1 среднее по пяти сидам, поэтому числа чуть другие).", ""]
    thr = range(8, 13)
    L += table(["", *(f"порог {h}" for h in thr), "15M+15G, порог 16"],
               [[f"ST{t}", *(f"{d['a2'][t]['single'][f'M@{h}']['cF1']:.2f}" for h in thr),
                 f"{d['a2'][t]['votes30']['15M+15G@16']['cF1']:.2f}"] for t in sts])
    best = {t: max(d["a2"][t]["single"][f"M@{h}"]["cF1"] for h in thr) for t in sts}
    gap = {t: d["a2"][t]["votes30"]["15M+15G@16"]["cF1"] - best[t] for t in sts}
    L += ["Отрыв смеси от Mistral с её лучшим по test порогом из 8–12: "
          + "; ".join(f"ST{t} {gap[t]:+.2f}" for t in sts)
          + ". Более строгим порогом одной Mistral прирост смеси на ST2 не объяснить; на ST3 часть прироста он даёт.", "",
          "### 15 Mistral + 15 Gemma, порог 16 из 30, на восьми корпусах", "",
          "Сид инференса 0, сравнение с 15 ответами Mistral (порог 8).", ""]
    L += table(["", "Корпус", "15 Mistral", "15 Gemma", "15M+15G", "Разность с Mistral [95%]", "Интервал"],
               [[f"ST{t}", x["corpus"], f"{x['M']:.2f}", f"{x['G']:.2f}", f"{x['mix16']:.2f}",
                 f"{x['diff']:+.2f} [{x['ci_low']:+.2f}; {x['ci_high']:+.2f}]", verdict(x)] for t in sts for x in d["a3"][t]])
    L += ["; ".join(f"ST{t}: разность положительна на {sum(x['diff'] > 0 for x in d['a3'][t])} корпусах из {len(d['a3'][t])}, "
                    f"интервал выше нуля на {sum(x['ci_low'] > 0 for x in d['a3'][t])}, среднее {np.mean([x['diff'] for x in d['a3'][t]]):+.2f}"
                    for t in sts) + ". rus, ukr и tat — переводы одних и тех же предложений, это не три независимых подтверждения.", "",
          "### Переносится ли сдвиг arousal с dev на test", "",
          f"Gemma, сид инференса 0, `b` по dev того же корпуса. Правило: abs(b) > {k} SE.", ""]
    g = [x for x in d["a5"]["shift"] if x["model"] == "G"]
    passed = lambda x: abs(x["b"]) > k * x["se"]  # noqa: E731
    L += table(["", "Корпус", "b (dev)", "SE", "Правило", "Ошибка arousal на test", "cF1 до", "cF1 после", "Прирост"],
               [[f"ST{x['subtask']}", x["corpus"], f"{x['b']:+.3f}", f"{x['se']:.3f}", "да" if passed(x) else "нет",
                 f"{x['arousal_error_test']:+.3f}", f"{x['before']:.2f}", f"{x['after']:.2f}", f"{x['after'] - x['before']:+.2f}"] for x in g])
    e = next(x for x in g if x["corpus"] == "eng-restaurant" and x["subtask"] == 2)
    L += [f"На eng-restaurant ST2 правило выполнено с запасом (b = {e['b']:+.3f}, это {abs(e['b']) / e['se']:.1f} SE), но на test завышение "
          f"только {e['arousal_error_test']:+.3f}, и cF1 {'упал' if e['after'] < e['before'] else 'вырос'}: {e['before']:.2f} → {e['after']:.2f}. "
          "Правило проверяет, что сдвиг есть на dev, а не что на test он такой же. Поэтому результат без поправки показываем всегда.", "",
          "### Что из этого нельзя использовать при выборе", "",
          "Преимущество этих вариантов видно только по test. Если какой-то из них понадобится, его нужно обосновать по dev или кросс-валидации:", "",
          "- пропорция 8+7 вместо равной;",
          "- порог 15 из 30 вместо большинства (16);",
          "- порог 9–10 из 15 для одной модели на ST3;",
          "- замена Gemma на Qwen3-32B;",
          "- величина и форма сдвига arousal, подобранные по кривой или ошибке на test.", ""]
    return L


def build_report(m: dict, cfg: dict, diag: dict) -> str:
    seeds, exp, sts = cfg["inference_seeds"], cfg["expected_percent"], [str(t) for t in cfg["subtasks"]]
    n, n10 = cfg["n_answers"], cfg["n_answers_submission"]
    L = ["# 01. Результаты на опубликованных ответах nchellwig", "",
         "Файл создаёт `run.py` из посчитанных значений, руками не править. План: `plan.md`, все числа: `metrics.json`.",
         f"Корпус {cfg['lang']}-{cfg['domain']}, без guidance. cF1 в процентах, официальный оценщик без `--do_norm`. "
         f"Интервалы: 95%, парный бутстрэп по отзывам, {cfg['n_boot']} выборок. Прирост в пунктах cF1.", "",
         "## Шаг 1. Воспроизведение", ""]
    rows = []
    for t in sts:
        for key, title in ((f"test_mistral_{n}", f"test, Mistral, {n} ответов"),
                           (f"test_gemma_{n}", f"test, Gemma, {n} ответов"),
                           (f"test_gemma_{n10}", f"test, Gemma, {n10} ответов")):
            r = m["step1"][t][key]
            e = exp.get(key, {}).get(t)
            rows.append([f"ST{t}", title, *(pct(x["cF1"]) for x in r["per_seed"]), f"**{pct(r['mean'])}**",
                         f"{e:.2f}" if e else "—",
                         sum(x["sentences_differ_from_published"] for x in r["per_seed"])])
        d = m["step2"][t]["dev"]
        rows.append([f"ST{t}", f"dev, Gemma, {n} ответов", pct(d["cF1"]), *["—"] * (len(seeds) - 1),
                     f"**{pct(d['cF1'])}**", f"{exp['dev_gemma_15'][t]:.2f}", d["sentences_differ_from_published"]])
    L += table(["", "Система", *(f"сид {s}" for s in seeds), "Среднее", "Опубликовано", "Отличий от файлов авторов"], rows)
    rep = sum(x["sentences_differ_if_repeats_vote"] for t in sts for r in m["step1"][t].values() for x in r["per_seed"])
    L += ["Последний столбец: сколько предложений (сумма по сидам) отличается от файлов, которые авторы получили "
          "своим голосованием (`exported_predictions/`), включая VA.",
          f"Если считать повторы ключа внутри ответа отдельными голосами, как в коде авторов, меняется предложений: {rep} "
          "(повторы удалены авторами ещё до записи ответов).",
          "Голосование без учёта регистра (только для справки, не используется), средний cF1: "
          + "; ".join(f"ST{t} {name} {pct(np.mean([x['cF1_ignore_case'] for x in m['step1'][t][f'test_{k}_{n}']['per_seed']]))}"
                      for t in sts for k, name in (("mistral", "Mistral"), ("gemma", "Gemma"))) + ".", "",
          "Сиды — это сиды инференса одной обученной модели, и ответы у них почти одинаковые. Разброс между ними "
          "не показывает разброс между обучениями.", "",
          "## Шаг 2. Сдвиг arousal Gemma: константа с dev, проверка на test", ""]
    rows = []
    for t in sts:
        e, g = m["step2"][t]["estimate"], m["step2"][t]["gain_mean_over_seeds"]
        rows.append([f"ST{t}", f"{e['b']:.3f}", f"{e['se']:.3f}", e["n_pairs"], cfg["expected_shift"][t],
                     "да" if e["rule_passed"] else "нет", pct(g["cf1_a"]), pct(g["cf1_b"]), ci(g),
                     bounds(m["step2"][t]["joint_ci_mean_over_seeds"])])
    L += table(["", "b (dev)", "SE", "Пар на dev", "Прежний расчёт b", f"abs(b) > {cfg['shift_min_se_ratio']} SE", "test до",
                "test после", "Прирост [95%], b фиксирована", "95% с погрешностью b"], rows)
    L += ["Последний столбец: в каждой выборке бутстрэпа заново берутся отзывы dev (по ним пересчитывается `b`) и, независимо, "
          "отзывы test. Это интервал, на который стоит опираться.", "", "По сидам инференса:", ""]
    L += table(["", "Сид", "до", "после", "Прирост [95%], b фиксирована", "95% с погрешностью b"],
               [[f"ST{t}", r["seed"], pct(r["before"]), pct(r["after"]), ci(r["gain"]), bounds(r["joint_ci"])]
                for t in sts for r in m["step2"][t]["per_seed"]])
    L += ["По полярности gold, только совпавшие пары test, среднее по сидам. Качество VA = 1 − расстояние/√128, в процентах. "
          "Ошибка arousal = среднее(предсказание − gold); на test это только диагностика, в `b` она не входит.", ""]
    names = {"positive": "valence ≥ 5", "negative": "valence < 5", "all": "все"}
    L += table(["", "Полярность", "Пар на сид", "Качество до", "Качество после", "Разность [95%]",
                "Ошибка arousal на dev", "на test до", "на test после"],
               [[f"ST{t}", names[k], f"{r['pairs_per_seed']:.1f}", pct(r["quality_before"]), pct(r["quality_after"]),
                 ci({**r, "diff": r["quality_diff"]}),
                 f"{d['arousal_error_before']:+.3f} ({d['pairs_per_seed']:.0f} пар)",
                 f"{r['arousal_error_before']:+.3f}", f"{r['arousal_error_after']:+.3f}"]
                for t in sts for k, r in m["step2"][t]["polarity_test"].items()
                for d in [m["step2"][t]["polarity_dev_before"][k]]])
    L += ["Ограничения:", "",
          "- Test-ответы Gemma получены моделью, обученной на train+dev, а `b` оценена по модели, обученной только на train. "
          "Это разные модели: обученная на train+dev уже видела dev-разметку, и её собственный сдвиг может отличаться. Чистая проверка "
          "требует test-ответов модели, обученной только на train.",
          "- `b` оценена по 48 предложениям dev. Интервал с погрешностью `b` учитывает малый размер dev, но не то, что у модели, "
          "обученной на train+dev, сдвиг может быть другим.",
          "- Сама идея сдвига появилась, когда средние VA по test уже встречались нам в конспектах. Константа от этого не зависит.",
          "", "## Шаг 3. Смесь Mistral и Gemma", "", "### 15 голосов", "",
          f"Порог {cfg['threshold']} из {cfg['n_answers']}. На каждом сиде инференса {cfg['n_subsets']} случайных выборок ответов "
          "без возвращения, обе модели с одного сида. cF1 считается для каждой выборки и затем усредняется.", ""]
    rows = []
    for t in sts:
        for name, r in m["step3"][t].items():
            rows.append([f"ST{t}", name, pct(r["mean"]), f"{100 * r['std_between_subsets']:.2f}",
                         f"{pct(r['p05'])}–{pct(r['p95'])}", pct(r["vs_mistral"]["cf1_a"]), ci(r["vs_mistral"]),
                         verdict(r["vs_mistral"]), pct(r["vs_gemma"]["cf1_a"]), ci(r["vs_gemma"]), verdict(r["vs_gemma"])])
    L += table(["", "Смесь", "cF1", "SD между выборками", "5–95% выборок", "15 Mistral", "Смесь − Mistral [95%]", "Интервал",
                "15 Gemma", "Смесь − Gemma [95%]", "Интервал"], rows)
    L += ["Из чего складывается разница:", ""]
    rows = []
    for t in sts:
        mixes = m["step3"][t]
        first = next(iter(mixes.values()))["breakdown"]
        for title, b in (("15 Mistral", first["mistral"]), ("15 Gemma", first["gemma"]),
                         *((name, r["breakdown"]["mix"]) for name, r in mixes.items())):
            rows.append([f"ST{t}", title, pct(b["cPrecision"]), pct(b["cRecall"]), f"{b['n_pred']:.0f}"])
    L += table(["", "Система", "cPrecision", "cRecall", "Предсказано кортежей"], rows)
    L += ["По сидам инференса (среднее по выборкам ± SD между выборками):", ""]
    L += table(["", "Смесь", "Сид", "Смесь cF1", "15 Mistral", "15 Gemma"],
               [[f"ST{t}", name, x["seed"], f"{pct(x['mean'])} ± {100 * x['std']:.2f}", pct(x["single_mistral"]), pct(x["single_gemma"])]
                for t in sts for name, r in m["step3"][t].items() for x in r["per_seed"]])
    mf = cfg["mix_full"]
    full_title = f"{mf['name'].replace('+', ' + ')}, порог {mf['threshold']} из {sum(mf['sizes'].values())}"
    L += [f"### 30 голосов: {full_title}", "",
          "Все 15 ответов каждой модели, обе с одного сида инференса, среднее по сидам. Случайных выборок здесь нет.", ""]
    L += table(["", *(f"сид {s}" for s in seeds), "Среднее", "95% самой cF1", "15 Mistral", "Смесь − Mistral [95%]", "Интервал",
                "15 Gemma", "Смесь − Gemma [95%]", "Интервал"],
               [[f"ST{t}", *(pct(x["cF1"]) for x in r["per_seed"]), f"**{pct(r['mean'])}**", bounds(r["cF1_ci"], ""),
                 pct(r["vs_mistral"]["cf1_a"]), ci(r["vs_mistral"]), verdict(r["vs_mistral"]),
                 pct(r["vs_gemma"]["cf1_a"]), ci(r["vs_gemma"]), verdict(r["vs_gemma"])]
                for t in sts for r in [m["step3_full"][t]]])
    L += table(["", "cPrecision", "cRecall", "Предсказано кортежей"],
               [[f"ST{t}", pct(b["cPrecision"]), pct(b["cRecall"]), f"{b['n_pred']:.0f}"]
                for t in sts for b in [m["step3_full"][t]["breakdown"]]])
    L += ["Рядом с лидером соревнования (PAI):", ""]
    lead = cfg["leader_percent"]
    L += table(["", "PAI", "Смесь, 30 голосов", "Смесь − PAI", "95% самой cF1 смеси"],
               [[f"ST{t}", f"{lead[t]:.2f}", pct(r["mean"]), f"{100 * r['mean'] - lead[t]:+.2f}", bounds(r["cF1_ci"], "")]
                for t in sts for r in [m["step3_full"][t]]])
    wide = [t for t in sts if 100 * m["step3_full"][t]["cF1_ci"]["ci_low"] <= lead[t] <= 100 * m["step3_full"][t]["cF1_ci"]["ci_high"]]
    L += ["Это не доказанная победа или поражение: каждая модель обучена один раз и на train+dev, разброс между обучениями неизвестен, "
          "предсказаний PAI у нас нет. Интервал самой cF1 шире отрыва; значение PAI лежит внутри него на "
          + (" и ".join(f"ST{t}" for t in wide) or "ни одной подзадаче") + ".", "",
          "### Как это понимать", "",
          "- Смесь проверяет **согласие двух отдельно обученных моделей**. Помогла ли именно другая базовая модель или хватило бы "
          "второго обучения той же, по этим данным сказать нельзя. Что важнее, покажет только сравнение со вторым обучением Mistral.",
          "- ST2: прирост к Mistral положительный во всех трёх вариантах смеси.",
          "- ST3: прирост **предварительно положительный, не доказан**: при 7M+8G и при 30 голосах интервал включает ноль.", "",
          "Ограничения:", "",
          "- Выборки по 15 голосов берутся из одних и тех же 15 ответов каждой модели и сильно пересекаются, поэтому SD между ними "
          "меньше, чем было бы у независимых прогонов.",
          "- Интервал отражает случайность набора отзывов, но не разброс между обучениями: каждая модель обучена один раз.",
          "- Смесь отбирает строже, чем одна модель: предсказанных кортежей меньше. Какая часть разницы идёт от согласия двух моделей, "
          "а какая от более строгого отбора, основной расчёт не разделяет; см. диагностику порогов ниже.",
          "- У 30 голосов смеси нет равного по числу голосов сравнения с одной моделью: 30 независимых ответов одной модели "
          "здесь взять негде, второй сид инференса почти повторяет первый. Поэтому смесь сравнивается с 15 ответами.",
          "- Сдвиг arousal для Mistral и смеси не считался: dev-ответов Mistral нет.", ""]
    L += diagnostics_section(diag, sts, cfg)
    L += ["## Итог", ""]
    ok = all(abs(100 * (m["step1"][t][k]["mean"] if k in m["step1"][t] else m["step2"][t]["dev"]["cF1"]) - v) < 0.00501
             for k, d in exp.items() for t, v in d.items())
    L.append("- Воспроизведение: " + ("все опубликованные цифры совпали до сотых." if ok else "ЕСТЬ РАСХОЖДЕНИЯ, см. таблицу шага 1."))
    for t in sts:
        g = m["step2"][t]["gain_mean_over_seeds"]
        j = m["step2"][t]["joint_ci_mean_over_seeds"]
        L.append(f"- Сдвиг arousal, Gemma ST{t}: {100 * g['diff']:+.2f}, с погрешностью b {bounds(j)}, интервал {verdict(j)}.")
    for t in sts:
        for name, r in m["step3"][t].items():
            L.append(f"- Смесь {name}, ST{t}: против Mistral {ci(r['vs_mistral'])}, интервал {verdict(r['vs_mistral'])}; "
                     f"против Gemma {ci(r['vs_gemma'])}, интервал {verdict(r['vs_gemma'])}.")
    for t in sts:
        r = m["step3_full"][t]
        L.append(f"- Смесь {full_title}, ST{t}: {pct(r['mean'])}, против Mistral {ci(r['vs_mistral'])}, интервал {verdict(r['vs_mistral'])}; "
                 f"против Gemma {ci(r['vs_gemma'])}, интервал {verdict(r['vs_gemma'])}.")
    L.append("- Согласие двух отдельно обученных моделей помогает на ST2. Для ST3 эффект предварительно положительный, не доказан. "
             "Всё это на одном обучении каждой модели.")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true",
                    help="мало выборок, результаты во временную папку")
    args = ap.parse_args()
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    out = HERE
    if args.quick:
        cfg.update(n_subsets=3, n_boot=200)
        out = Path(tempfile.mkdtemp(prefix="exp01_quick_"))
    (out / "predictions").mkdir(exist_ok=True)

    diag = load_diagnostics()
    exp = Experiment(cfg, out)
    metrics = {"config": cfg, "environment": {
        "python": platform.python_version(), "numpy": np.__version__,
        "official_commit": check_commit(exp.official, cfg["official_commit"]),
        "nchellwig_commit": check_commit(exp.nch, cfg["nchellwig_commit"])},
        "step1": {}, "step2": {}, "step3": {}, "step3_full": {}}
    for t in cfg["subtasks"]:
        print(f"ST{t}", flush=True)
        answers = {(m, s): exp.answers(m, t, "test", s) for m in cfg["models"] for s in cfg["inference_seeds"]}
        metrics["step1"][str(t)], preds = exp.reproduce(t, answers)
        metrics["step2"][str(t)] = exp.shift(t, preds)
        metrics["step3"][str(t)] = exp.mix(t, answers, preds)
        metrics["step3_full"][str(t)] = exp.mix_full(t, answers, preds)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(build_report(metrics, cfg, diag), encoding="utf-8")
    print(f"Готово: {out / 'report.md'}")


if __name__ == "__main__":
    main()
