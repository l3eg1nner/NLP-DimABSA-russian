"""Эксперимент 07: сдвиг valence вдобавок к сдвигу arousal в системах эксперимента 06, без GPU. Правила — в plan.md.

run.py dev   читает ответы только на dev, считает обе константы сдвига, пишет decisions.json.
run.py test  применяет готовый decisions.json к test, пишет metrics.json, predictions/ и report.md.

Запуски, голосование и оценка берутся из run.py эксперимента 06 (e6) и через него 05 (e5). Входы, сиды бутстрэпа
и порог в три стандартные ошибки — из config.json эксперимента 06.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("exp06_for_07", ROOT / "experiments/06_mistral_gemma_joint_ensemble_st2_st3/run.py")
e6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e6)  # он же добавляет src в sys.path
e5 = e6.e5

from dimabsa.bootstrap import bootstrap_diff_counts, review_counts, review_weights  # noqa: E402
from dimabsa.data import review_id, write_jsonl  # noqa: E402
from dimabsa.evaluate import D_MAX, fast_cf1, matched_pairs, to_records, va_quality  # noqa: E402
from dimabsa.shift import AROUSAL, VALENCE, apply_va_shift, bootstrap_shift, estimate_shift  # noqa: E402

FIELDS = {"valence": VALENCE, "arousal": AROUSAL}
# Вариант → какие константы он использует (если они прошли правило) и как называется.
VARIANTS = {"without_shift": (), "arousal": ("arousal",), "both": ("valence", "arousal")}
TITLES = {"without_shift": "Без сдвига", "arousal": "Только arousal (06)", "both": "Valence и arousal"}


# ---------- Сдвиг ----------
def used(decision: dict, variant: str) -> list[str]:
    """Какие константы действуют в варианте: нужные ему и прошедшие правило по dev."""
    return [k for k in VARIANTS[variant] if decision[k]["apply"]]


def shifted(pred: dict, decision: dict, variant: str) -> dict:
    keys = used(decision, variant)
    return apply_va_shift(pred, *(decision[k]["b"] if k in keys else 0.0 for k in FIELDS))


def loo_shifted(pred: dict, gold: dict, subtask: int, keys: list[str]) -> dict:
    """Сдвиг константами keys, которые для каждого отзыва оценены по остальным отзывам."""
    out = {}
    for r in dict.fromkeys(map(review_id, gold)):
        rest = {s: g for s, g in gold.items() if review_id(s) != r}
        b = [estimate_shift({s: pred[s] for s in rest}, rest, subtask, f, n_boot=100)["b"] if k in keys else 0.0  # погрешность не нужна
             for k, f in FIELDS.items()]
        out.update(apply_va_shift({s: pred[s] for s in gold if review_id(s) == r}, *b))
    return out


def boot_cf1_shifted(pred: dict, gold: dict, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """cF1 на бутстрэп-выборках test; b[i] — пара (b_v, b_a), пересчитанная по i-й выборке отзывов dev."""
    index = {r: i for i, r in enumerate(dict.fromkeys(map(review_id, gold)))}
    pairs = [(index[review_id(s)], *p[-2:], *q[-2:]) for s, g in gold.items() for p, q in matched_pairs(pred[s], g)]
    rev, v, a, gold_v, gold_a = np.array(pairs).T
    rev, counts = rev.astype(int), review_counts(pred, gold)
    tp = np.empty(len(w))
    for i in range(0, len(w), 500):
        sl = slice(i, i + 500)
        x, y = (np.round(np.clip(z - b[sl, k, None], 1, 9), 2) for k, z in enumerate((v, a)))
        tp[sl] = (w[sl][:, rev] * np.maximum(0, 1 - np.hypot(x - gold_v, y - gold_a) / D_MAX)).sum(axis=1)
    return 2 * tp / np.maximum(w @ (counts[:, 1] + counts[:, 2]), 1)


def polarity(pred: dict, gold: dict) -> dict:
    """Совпавшие с gold пары отдельно при valence gold ≥ 5 и < 5: средние ошибки «предсказание − gold» и качество VA."""
    out = {}
    for name, positive in (("positive", True), ("negative", False)):
        pairs = [(p, q) for s, g in gold.items() for p, q in matched_pairs(pred[s], g) if (q[VALENCE] >= 5) is positive]
        out[name] = {"n_pairs": len(pairs)}
        if pairs:
            out[name] |= {f"{k}_error": float(np.mean([p[f] - q[f] for p, q in pairs])) for k, f in FIELDS.items()}
            out[name]["va_quality"] = float(np.mean([va_quality(p, q) for p, q in pairs]))
    return out


# ---------- Шаги ----------
class Experiment(e6.Experiment):
    def __init__(self, cfg: dict):
        folder = ROOT / cfg["exp06"]
        raw = {k: (folder / f"{k}.json").read_bytes() for k in ("config", "decisions", "metrics")}
        old = {k: json.loads(x) for k, x in raw.items()}
        super().__init__({**old["config"], "groups": {g: old["config"]["groups"][g] for g in cfg["groups"]}, "comparisons": []})
        if old["decisions"]["inputs"] != old["metrics"]["inputs"] or old["decisions"]["inputs"]["runs"] != self.inputs["runs"]:
            raise SystemExit(f"{folder}: decisions.json и metrics.json получены по разным входам или не по этим запускам")
        self.cfg07, self.old_decisions, self.old_metrics = cfg, old["decisions"]["systems"], old["metrics"]["test"]["systems"]
        self.inputs |= {"config_sha256": e5.config_sha(cfg), "exp06": {f"{k}_sha256": e5.sha(x) for k, x in raw.items()}}

    def decide(self, preds: dict, gold: dict) -> dict:
        """Константы каждой системы по dev её подзадачи и cF1 на dev, где константы для каждого отзыва оценены без него."""
        c, systems, counts = self.cfg, {}, {}
        for n, p in preds.items():
            t, x = self.subtask[n], {}
            for k, f in FIELDS.items():
                e = estimate_shift(p, gold[t], t, f, n_boot=c["n_boot"], seed=c["bootstrap_seed_dev"])
                x[k] = {**e, "apply": e5.shift_passes(e["b"], e["se"], c["shift_min_se_ratio"])}
            if not e5.same(e5.rounded(x["arousal"]), {k: self.old_decisions[n][k] for k in x["arousal"]}):
                raise SystemExit(f"{n}: сдвиг arousal не тот, что в decisions.json эксперимента 06")
            loo = {v: loo_shifted(p, gold[t], t, used(x, v)) for v in VARIANTS}
            counts[n] = {v: review_counts(q, gold[t]) for v, q in loo.items()}
            systems[n] = {**x, "dev_cF1": {v: fast_cf1(q, gold[t]) for v, q in loo.items()}}
        # Интервал прироста на dev погрешность самих констант не учитывает.
        groups = {g: {"dev_cF1": {v: mean(systems[n]["dev_cF1"][v] for n in names) for v in VARIANTS},
                      "both_minus_arousal": bootstrap_diff_counts(*([counts[n][v] for n in names] for v in ("arousal", "both")),
                                                                  c["n_boot"], c["bootstrap_seed_dev"])}
                  for g, names in self.groups.items()}
        return e5.rounded({"systems": systems, "groups": groups})

    def dev(self) -> dict:
        records, gold, preds = self.load("dev")
        for n, p in preds.items():
            self.official_score(n, p, records, gold)
        return {"inputs": self.inputs, **self.decide(preds, gold)}

    def test(self, decisions: dict) -> tuple[dict, dict[str, tuple[int, dict]]]:
        """Метрики и предсказания. Решения берутся из decisions; по dev они только сверяются."""
        c = self.cfg
        if decisions.get("inputs") != self.inputs:
            raise SystemExit("decisions.json получен по другим входным файлам или с другим config.json:\n"
                             + "\n".join(e5.changed(decisions.get("inputs", {}), self.inputs)))
        decided = {k: x for k, x in decisions.items() if k != "inputs"}
        _, dev_gold, dev_preds = self.load("dev")
        if not e5.same(decided, self.decide(dev_preds, dev_gold)):
            raise SystemExit("decisions.json не совпадает с расчётом по тем же ответам dev: файл правили руками "
                             "или после шага dev изменился код")
        records, gold, raw = self.load("test")
        preds = {v: {n: shifted(p, decided["systems"][n], v) for n, p in raw.items()} for v in VARIANTS}
        self.check_previous(preds["without_shift"], preds["arousal"], gold)
        official = {v: {n: self.official_score(n, p, records, gold) for n, p in ps.items()} for v, ps in preds.items()}
        self.check_exp06(official)

        w = review_weights(len(set(map(review_id, gold[2]))), c["n_boot"], c["bootstrap_seed_test"])
        boot: dict[str, dict] = {v: {} for v in VARIANTS}
        for n, p in raw.items():
            t = self.subtask[n]
            b = np.column_stack([bootstrap_shift(dev_preds[n], dev_gold[t], t, f, n_boot=c["n_boot"], seed=c["bootstrap_seed_dev"])
                                 for f in FIELDS.values()])
            if len(b) != c["n_boot"]:
                raise SystemExit(f"{n}: в части выборок dev нет совпавших пар, погрешность сдвига не оценить")
            for v in VARIANTS:
                mask = [k in used(decided["systems"][n], v) for k in FIELDS]
                boot[v][n] = boot_cf1_shifted(p, gold[t], w, b * mask) if any(mask) else e5.boot_cf1(review_counts(p, gold[t]), w)
        scores = {v: e5.Scores({n: r["cF1"] for n, r in official[v].items()}, boot[v]) for v in VARIANTS}

        groups = {g: {"systems": names, "n_pred": mean(sum(map(len, raw[n].values())) for n in names),
                      "variants": {v: {**scores[v].value(names), **{k: mean(official[v][n][k] for n in names) for k in ("cPrecision", "cRecall")}}
                                   for v in VARIANTS},
                      **{f"both_minus_{v}": e5.difference(scores["both"], names, scores[v], names) for v in ("arousal", "without_shift")}}
                  for g, names in self.groups.items()}
        metrics = e5.rounded({
            "config": {"exp07": self.cfg07, "exp06": c}, "inputs": self.inputs, "decisions": decided,
            "test": {"groups": groups, "systems": {n: {v: official[v][n] for v in VARIANTS} for n in raw}},
            "diagnostics_not_for_selection": {"polarity": {n: {v: polarity(preds[v][n], gold[self.subtask[n]]) for v in ("arousal", "both")}
                                                           for n in raw}}})
        mains = [n for g in self.cfg07["main_groups"] for n in self.groups[g]]
        return metrics, {f"test_{n}_va_shifted": (self.subtask[n], preds["both"][n]) for n in mains}

    def check_exp06(self, official: dict) -> None:
        """Варианты «без сдвига» и «только arousal» обязаны дать cF1 из metrics.json эксперимента 06."""
        for v, state in (("without_shift", "without_shift"), ("arousal", "final")):
            for n, r in official[v].items():
                want = self.old_metrics[n][state]["cF1"]
                if abs(r["cF1"] - want) > 1e-7:
                    raise SystemExit(f"{n}, {v}: cF1 {100 * r['cF1']:.4f} разошлась с экспериментом 06: {100 * want:.4f}")


# ---------- Отчёт ----------
def title(exp: Experiment, g: str) -> str:
    t = exp.cfg["groups"][g]["title"]
    return f"**{t}**" if g in exp.cfg07["main_groups"] else t


def system_titles(exp: Experiment) -> dict[str, str]:
    return {n: exp.cfg["groups"][g]["title"] + (f" ({'+'.join(exp.members[n])})" if len(names) > 1 else "")
            for g, names in exp.groups.items() for n in names}


def dev_tables(exp: Experiment, d: dict) -> list[str]:
    L = e5.table(["Система", "Пар", "b_v", "SE", "Сдвиг valence", "b_a", "SE", "Сдвиг arousal", *(f"cF1: {x.lower()}" for x in TITLES.values())],
                 [[t, (x := d["systems"][n])["valence"]["n_pairs"],
                   *(y for k in FIELDS for y in (f"{x[k]['b']:+.3f}", f"{x[k]['se']:.3f}", e5.shift_cell(x[k]))),
                   *(e5.pct(x["dev_cF1"][v]) for v in VARIANTS)] for n, t in system_titles(exp).items()])
    L += ["cF1 на dev: константы для каждого отзыва оценены по остальным отзывам; на test идут константы по всему dev.", ""]
    L += e5.table(["Система", "cF1: только arousal", "cF1: оба сдвига", "Прирост [95%]"],
                  [[exp.cfg["groups"][g]["title"], *(e5.pct(x["dev_cF1"][v]) for v in ("arousal", "both")), e5.dif(x["both_minus_arousal"])]
                   for g, x in d["groups"].items()])
    return L + ["Интервал прироста на dev не учитывает погрешность констант.", ""]


def build_report(exp: Experiment, m: dict) -> str:
    c, groups, pol = exp.cfg, m["test"]["groups"], m["diagnostics_not_for_selection"]["polarity"]

    def above(r):
        return f"{e5.dif(r)}, {'выше нуля' if r['ci_low'] > 0 else 'ниже нуля' if r['ci_high'] < 0 else 'включает ноль'}"
    L = ["# 07. Сдвиг valence и arousal в общем голосовании, rus ST2 и ST3", "",
         "Файл создаёт `run.py test`, руками не править. Правила: `plan.md`, решения по dev: `decisions.json`, все числа: `metrics.json`.",
         f"cF1 в процентах, официальный оценщик. Интервалы 95%, бутстрэп по отзывам, {c['n_boot']} выборок, с погрешностью обеих констант; "
         "разброс между обучениями не учтён. Системы 04 и 05 — среднее двух пар сидов.", "", "## Результаты, test", ""]
    L += e5.table(["Система", "Вариант", "cF1 [95%]", "cPrec", "cRec"],
                  [[title(exp, g), f"**{TITLES[v]}**" if v == "both" else TITLES[v], f"**{e5.val(r)}**" if v == "both" else e5.val(r),
                    e5.pct(r["cPrecision"]), e5.pct(r["cRecall"])] for g, x in groups.items() for v, r in x["variants"].items()])
    L += ["Ориентиры: " + ", ".join(f"{k} {v:.2f}" for k, v in c["references_percent"].items()) + ".", "", "## Сравнения, test", ""]
    L += e5.table(["Система", "**Оба сдвига − только arousal**", "Оба сдвига − без сдвига"],
                  [[title(exp, g), f"**{above(x['both_minus_arousal'])}**", above(x["both_minus_without_shift"])] for g, x in groups.items()])
    L += ["Улучшение — разность, у которой 95% интервал выше нуля.", "", "## Решения по dev", "", *dev_tables(exp, m["decisions"]),
          "## Диагностика, не для выбора", "",
          "Совпавшие с gold пары test. Ошибка — среднее «предсказание − gold», качество VA — 1 − расстояние/√128. "
          "«A → B»: только arousal → оба сдвига.", ""]

    def arrow(n, sign, key, fmt):
        return " → ".join(format(pol[n][v][sign][key], fmt) for v in ("arousal", "both"))
    L += e5.table(["Система", "Valence gold", "Пар", "Ошибка valence", "Ошибка arousal", "Качество VA"],
                  [[t, name, k, *([arrow(n, sign, "valence_error", "+.3f"), arrow(n, sign, "arousal_error", "+.3f"),
                                   arrow(n, sign, "va_quality", ".4f")] if k else ["—"] * 3)]
                   for n, t in system_titles(exp).items() for sign, name in (("positive", "≥ 5"), ("negative", "< 5"))
                   for k in [pol[n]["both"][sign]["n_pairs"]]])
    return "\n".join(L)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("dev", "test"))
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--out", type=Path, default=HERE, help="куда писать результаты")
    args = parser.parse_args(argv)
    path = args.out / "decisions.json"
    if args.step == "test" and not path.is_file():
        raise SystemExit(f"Нет {path}: сначала выполните run.py dev. Без решений по dev test не считаем")
    exp = Experiment(json.loads(args.config.read_text(encoding="utf-8")))
    if args.step == "dev":
        text = e5.dump(exp.dev())
        if path.is_file() and not e5.same(json.loads(path.read_text(encoding="utf-8")), json.loads(text)):
            raise SystemExit(f"{path} уже есть и отличается от нового расчёта, не перезаписываю: решения фиксируются один раз")
        args.out.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            path.write_text(text, encoding="utf-8")
        print("\n".join(dev_tables(exp, json.loads(text))))
        print(f"Решения: {path}. Закоммитьте файл до шага test")
        return
    metrics, preds = exp.test(json.loads(path.read_text(encoding="utf-8")))
    report = build_report(exp, metrics)
    folder = args.out / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (subtask, p) in preds.items():
        write_jsonl(folder / f"{name}.jsonl", to_records(p, subtask))
    (args.out / "metrics.json").write_text(e5.dump(metrics), encoding="utf-8")
    (args.out / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
