"""Эксперимент 09: одна Mistral вместо восьми моделей эксперимента 07, rus ST2 и ST3, без GPU. Правила — в plan.md.

run.py dev   читает ответы только на dev, считает обе константы сдвига, пишет decisions.json.
run.py test  применяет готовый decisions.json к test, пишет metrics.json, predictions/ и report.md.

Чтение запусков и голосование — из run.py эксперимента 06 (e6), сдвиги — из 07 (e7), бутстрэп и таблицы — из 05 (e5).
Входы, сиды бутстрэпа и порог в три стандартные ошибки — из config.json эксперимента 06.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("exp07_for_09", ROOT / "experiments/07_valence_and_arousal_shift_st2_st3/run.py")
e7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e7)  # он же добавляет src в sys.path
e5, e6 = e7.e5, e7.e6

from dimabsa.bootstrap import review_counts, review_weights  # noqa: E402
from dimabsa.data import review_id, write_jsonl  # noqa: E402
from dimabsa.evaluate import fast_cf1, to_records  # noqa: E402
from dimabsa.shift import bootstrap_shift, estimate_shift  # noqa: E402

VARIANTS = ("without_shift", "both")


class Experiment(e6.Experiment):
    def __init__(self, cfg: dict):
        raw06 = (ROOT / cfg["exp06"] / "config.json").read_bytes()
        raw07 = {k: (ROOT / cfg["exp07"] / f"{k}.json").read_bytes() for k in ("decisions", "metrics")}
        super().__init__({**json.loads(raw06), "groups": cfg["groups"], "comparisons": cfg["comparisons"]})
        # decisions.json экспериментов 04 и 05 лежат рядом с их metrics.json.
        raw = {t: (ROOT / self.cfg["sources"][str(t)]["metrics"]).with_name("decisions.json").read_bytes() for t in e6.SUBTASKS}
        self.cfg09 = cfg
        self.n_answers = {n: cfg["groups"][g]["n_answers"] for g, names in self.groups.items() for n in names}
        self.exp07_systems = [n for g in cfg["exp07_groups"] for n in self.groups[g]]
        self.old07 = {k: json.loads(x) for k, x in raw07.items()}
        # Одиночная Mistral → подзадача и имя той же модели в экспериментах 04 и 05.
        self.old_single = {n: (self.subtask[n], role) for g in cfg["main_groups"] for n in self.groups[g]
                           for role, m in self.cfg["sources"][str(self.subtask[n])]["models"].items() if [m] == self.members[n]}
        self.old_decisions = {t: json.loads(x)["arousal_shift"] for t, x in raw.items()}
        self.inputs |= {"config_sha256": e5.config_sha(cfg), "exp06": {"config_sha256": e5.sha(raw06)},
                        "exp07": {f"{k}_sha256": e5.sha(x) for k, x in raw07.items()}}
        for t, x in raw.items():
            self.inputs["previous"][f"st{t}"]["decisions_sha256"] = e5.sha(x)

    def load(self, split: str) -> tuple[dict, dict, dict]:
        """То же, что в 06, но число первых ответов каждой модели у системы своё."""
        preds = {}
        for k in sorted(set(self.n_answers.values())):
            part = copy.copy(self)
            part.cfg = {**self.cfg, "n_answers": k}
            part.members = {n: m for n, m in self.members.items() if self.n_answers[n] == k}
            records, gold, found = e6.Experiment.load(part, split)
            preds |= found
        return records, gold, {n: preds[n] for n in self.members}

    def decide(self, preds: dict, gold: dict) -> dict:
        """Константы каждой системы по dev её подзадачи и cF1 на dev, где константы для каждого отзыва оценены без него."""
        c, out = self.cfg, {}
        for n, p in preds.items():
            t, x = self.subtask[n], {}
            for k, f in e7.FIELDS.items():
                e = estimate_shift(p, gold[t], t, f, n_boot=c["n_boot"], seed=c["bootstrap_seed_dev"])
                x[k] = {**e, "apply": e5.shift_passes(e["b"], e["se"], c["shift_min_se_ratio"])}
            if n in self.old_single:
                s, role = self.old_single[n]
                if not e5.same(e5.rounded(x["arousal"]), self.old_decisions[s][role]):
                    raise SystemExit(f"{n}: сдвиг arousal не тот, что у {role} в decisions.json прежнего эксперимента (ST{s})")
            out[n] = {**x, "dev_cF1": {v: fast_cf1(e7.loo_shifted(p, gold[t], t, e7.used(x, v)), gold[t]) for v in VARIANTS}}
        return e5.rounded(out)

    def own(self, preds: dict) -> dict:
        """Системы этого эксперимента: все, кроме 07, у которой решения уже есть."""
        return {n: p for n, p in preds.items() if n not in self.exp07_systems}

    def dev(self) -> dict:
        records, gold, preds = self.load("dev")
        preds = self.own(preds)
        for n, p in preds.items():
            self.official_score(n, p, records, gold)
        return {"inputs": self.inputs, "systems": self.decide(preds, gold)}

    def test(self, decisions: dict) -> tuple[dict, dict[str, tuple[int, dict]]]:
        """Метрики и предсказания. Решения берутся из decisions; по dev они только сверяются."""
        c = self.cfg
        if decisions.get("inputs") != self.inputs:
            raise SystemExit("decisions.json получен по другим входным файлам или с другим config.json:\n"
                             + "\n".join(e5.changed(decisions.get("inputs", {}), self.inputs)))
        _, dev_gold, dev_preds = self.load("dev")
        decided = self.decide(dev_preds, dev_gold)
        if not e5.same(decisions.get("systems"), self.own(decided)):
            raise SystemExit("decisions.json не совпадает с расчётом по тем же ответам dev: файл правили руками "
                             "или после шага dev изменился код")
        for n in self.exp07_systems:
            old = self.old07["decisions"]["systems"][n]
            if not all(e5.same(decided[n][k], old[k]) for k in e7.FIELDS):
                raise SystemExit(f"{n}: константы сдвига не те, что в decisions.json эксперимента 07")
        decided |= decisions["systems"] | {n: self.old07["decisions"]["systems"][n] for n in self.exp07_systems}

        records, gold, raw = self.load("test")
        preds = {v: {n: e7.shifted(p, decided[n], v) for n, p in raw.items()} for v in VARIANTS}
        official = {v: {n: self.official_score(n, p, records, gold) for n, p in ps.items()} for v, ps in preds.items()}
        for (n, v), want in self.expected().items():
            if abs(official[v][n]["cF1"] - want) > 1e-7:
                raise SystemExit(f"{n}, {v}: cF1 {100 * official[v][n]['cF1']:.4f} разошлась с прежним экспериментом: {100 * want:.4f}")

        w = review_weights(len(set(map(review_id, gold[2]))), c["n_boot"], c["bootstrap_seed_test"])
        boot: dict[str, dict] = {v: {} for v in VARIANTS}
        for n, p in raw.items():
            t = self.subtask[n]
            b = np.column_stack([bootstrap_shift(dev_preds[n], dev_gold[t], t, f, n_boot=c["n_boot"], seed=c["bootstrap_seed_dev"])
                                 for f in e7.FIELDS.values()])  # обе константы i-й строки — по одной выборке отзывов dev
            if len(b) != c["n_boot"]:
                raise SystemExit(f"{n}: в части выборок dev нет совпавших пар, погрешность сдвига не оценить")
            for v in VARIANTS:
                mask = [k in e7.used(decided[n], v) for k in e7.FIELDS]
                boot[v][n] = e7.boot_cf1_shifted(p, gold[t], w, b * mask) if any(mask) else e5.boot_cf1(review_counts(p, gold[t]), w)
        scores = {v: e5.Scores({n: r["cF1"] for n, r in official[v].items()}, boot[v]) for v in VARIANTS}

        def value(v, names):
            return {**scores[v].value(names), **{k: mean(official[v][n][k] for n in names) for k in ("cPrecision", "cRecall")}}
        metrics = e5.rounded({
            "config": {"exp09": self.cfg09, "exp06": c}, "inputs": self.inputs, "decisions": decided,
            "test": {"groups": {g: {"systems": names, **{v: value(v, names) for v in VARIANTS}} for g, names in self.groups.items()},
                     "systems": {n: {v: value(v, [n]) for v in VARIANTS} for n in raw},
                     "comparisons": [{**x, **{v: e5.difference(scores[v], self.groups[x["new"]], scores[v], self.groups[x["base"]])
                                              for v in VARIANTS}} for x in c["comparisons"]]}})
        mains = [n for g in self.cfg09["main_groups"] for n in self.groups[g]]
        return metrics, {f"test_{n}_va_shifted": (self.subtask[n], preds["both"][n]) for n in mains}

    def expected(self) -> dict[tuple[str, str], float]:
        """Известные cF1 на test: система 07 и одиночные Mistral без сдвига из 04 и 05."""
        out = {(n, v): self.old07["metrics"]["test"]["systems"][n][v]["cF1"] for n in self.exp07_systems for v in VARIANTS}
        return out | {(n, "without_shift"): self.source[t]["test"]["systems"][role]["without_shift"]["cF1"]
                      for n, (t, role) in self.old_single.items()}


# ---------- Отчёт ----------
def title(exp: Experiment, g: str) -> str:
    t = exp.cfg09["groups"][g]["title"]
    return f"**{t}**" if g in exp.cfg09["main_groups"] else t


def dev_table(exp: Experiment, d: dict) -> list[str]:
    rows = []
    for g, names in exp.groups.items():
        for n in (n for n in names if n in d):
            x, votes = d[n], len(exp.members[n]) * exp.n_answers[n]
            rows.append([f"{exp.cfg09['groups'][g]['title']} ({'+'.join(exp.members[n])})", f"{votes} / {votes // 2 + 1}", x["valence"]["n_pairs"],
                         *(y for k in e7.FIELDS for y in (f"{x[k]['b']:+.3f}", f"{x[k]['se']:.3f}", e5.shift_cell(x[k]))),
                         *(e5.pct(x["dev_cF1"][v]) for v in VARIANTS)])
    return e5.table(["Система", "Голосов / порог", "Пар", "b_v", "SE", "Сдвиг valence", "b_a", "SE", "Сдвиг arousal", "cF1 без сдвига",
                     "cF1 с двумя сдвигами"], rows) + [
        "cF1 на dev: константы для каждого отзыва оценены по остальным отзывам; на test идут константы по всему dev.", ""]


def build_report(exp: Experiment, m: dict) -> str:
    c, t = exp.cfg, m["test"]

    def above(r):
        return f"{e5.dif(r)}, {'выше нуля' if r['ci_low'] > 0 else 'ниже нуля' if r['ci_high'] < 0 else 'включает ноль'}"

    def prec_rec(r):
        return f"{e5.pct(r['cPrecision'])} / {e5.pct(r['cRecall'])}"
    L = ["# 09. Одна Mistral вместо восьми моделей, rus ST2 и ST3", "",
         "Файл создаёт `run.py test`, руками не править. Правила: `plan.md`, решения по dev: `decisions.json`, все числа: `metrics.json`.",
         f"cF1 в процентах, официальный оценщик. Интервалы 95%, бутстрэп по отзывам, {c['n_boot']} выборок, с погрешностью обеих констант; "
         "разброс между обучениями не учтён. M — Mistral, G — Gemma, 0 и 1 — сиды, `t` — модели ST3.", "", "## Результаты, test", ""]
    rows = []
    for g, names in exp.groups.items():
        for label, x in [(title(exp, g) + (", среднее двух сидов" if len(names) > 1 else ""), t["groups"][g]),
                         *((f"— {'+'.join(exp.members[n])}", t["systems"][n]) for n in names if len(names) > 1)]:
            rows.append([label, e5.val(x["without_shift"]), f"**{e5.val(x['both'])}**", prec_rec(x["without_shift"]), prec_rec(x["both"])])
    L += e5.table(["Система", "Без сдвига [95%]", "**Два сдвига [95%]**", "cPrec / cRec без сдвига", "cPrec / cRec с двумя сдвигами"], rows)
    L += ["## Главный вопрос: не ниже PAI", ""]
    pai = {g: (t["groups"][g]["both"]["cF1"], c["references_percent"][ref]) for g, ref in exp.cfg09["main_groups"].items()}
    L += e5.table(["Система", "cF1 с двумя сдвигами", "PAI", "Не ниже"],
                  [[title(exp, g), e5.pct(x), f"{y:.2f}", "да" if 100 * x >= y else "нет"] for g, (x, y) in pai.items()])
    L += [f"Успех по плану (не ниже на обеих подзадачах): **{'да' if all(100 * x >= y for x, y in pai.values()) else 'нет'}**. "
          "Предсказаний PAI нет, значимость не проверить.", "", "## Сравнения, test", ""]
    L += e5.table(["Вопрос", "Сравнение", "**Обе с двумя сдвигами**", "Справка: обе без сдвига"],
                  [[x["question"], f"{title(exp, x['new'])} − {title(exp, x['base'])}", f"**{above(x['both'])}**", above(x["without_shift"])]
                   for x in t["comparisons"]])
    return "\n".join([*L, "## Решения по dev", "", *dev_table(exp, m["decisions"])])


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
        print("\n".join(dev_table(exp, json.loads(text)["systems"])))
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
