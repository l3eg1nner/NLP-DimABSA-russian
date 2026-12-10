"""Эксперимент 04: итоговая система из ответов эксперимента 03, без GPU. Правила описаны в plan.md.

run.py dev   читает разобранные ответы только на dev, считает константы сдвига и решения, пишет decisions.json.
run.py test  применяет готовый decisions.json к test, пишет metrics.json, predictions/ и report.md.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path, PurePosixPath

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dimabsa.bootstrap import review_counts, review_weights  # noqa: E402
from dimabsa.data import load_gold, records_to_dict, review_id, write_jsonl  # noqa: E402
from dimabsa.evaluate import D_MAX, clip_va, fast_cf1, matched_pairs, score, to_records, va_quality  # noqa: E402
from dimabsa.shift import (apply_arousal_shift, bootstrap_arousal_shift,  # noqa: E402
                           estimate_arousal_shift)
from dimabsa.voting import vote  # noqa: E402

SPLITS = ("dev", "test")
# Поля RunConfig (src/llm_sft/config.py), которые у Mistral и Gemma должны совпадать.
SHARED_TRAIN = ("backend", "lora_r", "lora_alpha", "learning_rate", "effective_batch", "epochs", "data_mode", "data_commit")
SHARED_GENERATION = ("temperature", "max_new_tokens")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def config_sha(cfg: dict) -> str:
    return sha(json.dumps(cfg, ensure_ascii=False, sort_keys=True).encode())


# ---------- Входные файлы ----------
class BadRun(Exception):
    """Архив или папка не годится; текст объясняет почему."""


class RunFiles:
    """Запуск эксперимента 03: zip-архив из Colab или распакованная папка. Файлы могут быть сжаты в .gz."""

    def __init__(self, path: Path):
        self.path, self.is_zip = path, path.suffix == ".zip"
        if self.is_zip:
            with zipfile.ZipFile(path) as z:
                self.names = {n for n in z.namelist() if not n.endswith("/")}
        else:
            self.names = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
        self.folders = sorted({PurePosixPath(n).parent for n in self.names
                               if PurePosixPath(n).name.startswith("parsed_answers_")})

    def read(self, name: str) -> bytes:
        """Файл из папки с ответами; train_meta.json в архиве лежит уровнем выше."""
        folder = self.folders[0]
        for full in (str(d / (name + end)) for d in (folder, folder.parent) for end in ("", ".gz")):
            if full in self.names:
                if self.is_zip:
                    with zipfile.ZipFile(self.path) as z:
                        data = z.read(full)
                else:
                    data = (self.path / full).read_bytes()
                return gzip.decompress(data) if full.endswith(".gz") else data
        raise BadRun(f"нет файла {name}")


def check_run(files: RunFiles, cfg: dict) -> tuple[str, dict]:
    """Чей это запуск (M0, M1, G0, G1) и его описание с хэшами. Содержимое ответов здесь не разбирается."""
    if len(files.folders) != 1:
        raise BadRun(f"ожидалась одна папка с ответами, найдено {len(files.folders)}: {list(map(str, files.folders))}")
    raw = {n: files.read(n) for n in ("config.json", "train_meta.json")}
    run, trained = json.loads(raw["config.json"]), json.loads(raw["train_meta.json"])["identity"]
    role = next((r for r, x in cfg["runs"].items() if all(run.get(k) == x[k] for k in ("model_key", "seed"))), None)
    if role is None:
        raise BadRun(f"модель {run.get('model_key')!r} с сидом обучения {run.get('seed')!r} в эксперименте 04 не участвует")
    need = {**cfg["run_requirements"], **cfg["runs"][role]}
    wrong = [f"{k} = {run.get(k)!r}, нужно {v!r}" for k, v in need.items() if run.get(k) != v]
    wrong += [f"{k} = {trained[k]!r} у обученного адаптера, нужно {v!r}" for k, v in need.items()
              if k in trained and trained[k] != v]
    if not isinstance(run.get("gen_seed"), int):
        wrong.append("в config.json нет gen_seed")
    for s in SPLITS:
        name = f"parsed_answers_{s}.jsonl"
        try:
            raw[name] = files.read(name)
        except BadRun as e:
            wrong.append(str(e))
            continue
        lines = sum(1 for x in raw[name].split(b"\n") if x.strip())
        expected = cfg["n_sentences"][s] * need["n_samples"]
        if lines != expected:
            wrong.append(f"{s}: ответов {lines}, нужно {expected} ({cfg['n_sentences'][s]} предложений по {need['n_samples']})")
    if wrong:
        raise BadRun(f"это {role}, но " + "; ".join(wrong))
    return role, {"model_key": run["model_key"], "seed": run["seed"], "n_samples": run["n_samples"],
                  "gen_seed": run["gen_seed"], "sha256": {n: sha(b) for n, b in raw.items()}}


def check_same_recipe(found: dict[str, RunFiles], cfg: dict) -> None:
    """Два сида одной модели отличаются только сидом, Mistral и Gemma обучены и отвечали по одному рецепту."""
    trained = {r: json.loads(f.read("train_meta.json"))["identity"] for r, f in found.items()}
    generated = {r: json.loads(f.read("config.json")) for r, f in found.items()}
    errors = [f"{r}: в {name} нет поля {k}" for name, data, keys in
              (("train_meta.json", trained, SHARED_TRAIN), ("config.json", generated, SHARED_GENERATION))
              for r, x in data.items() for k in keys if k not in x]

    def compare(a, b, data, keys, what):
        errors.extend(f"{what}: {k} = {data[a].get(k)!r} у {a} и {data[b].get(k)!r} у {b}"
                      for k in keys if data[a].get(k) != data[b].get(k))
    first = {}  # первый запуск каждой модели
    for r in found:
        a = first.setdefault(cfg["runs"][r]["model_key"], r)
        compare(a, r, trained, sorted((trained[a].keys() | trained[r].keys()) - {"seed"}), "обучение двух сидов одной модели")
    a, *others = first.values()
    for b in others:
        compare(a, b, trained, SHARED_TRAIN, "обучение разных моделей")
    for r in found:
        compare(a, r, generated, SHARED_GENERATION, "генерация")
    if errors:
        raise SystemExit("Запуски получены с разными параметрами, сравнивать их нельзя:\n" + "\n".join(f"  {e}" for e in errors))


def find_runs(runs_dir: Path, cfg: dict) -> tuple[dict[str, RunFiles], dict[str, dict]]:
    """Все четыре запуска из папки. Если какого-то нет, останавливаемся: усечённый вариант не считаем."""
    if not runs_dir.is_dir():
        raise SystemExit(f"Нет папки с запусками: {runs_dir}")
    found, info, rejected = {}, {}, []
    for path in sorted(p for p in runs_dir.iterdir() if p.is_dir() or p.suffix == ".zip"):
        try:
            files = RunFiles(path)
            if not files.folders:
                continue
            role, about = check_run(files, cfg)
        except (BadRun, zipfile.BadZipFile, zlib.error, OSError, EOFError, ValueError, KeyError) as e:
            rejected.append(f"{path.name}: {e if isinstance(e, BadRun) else f'не читается ({type(e).__name__}: {e})'}")
            continue
        if role in found and info[role] != about:
            raise SystemExit(f"Два разных запуска {role}: {found[role].path.name} и {path.name}. Оставьте один")
        if role not in found:  # архив и его распакованная копия — одно и то же
            found[role], info[role] = files, about
    missing = [r for r in cfg["runs"] if r not in found]
    if missing:
        text = [f"Найдены запуски: {', '.join(sorted(found)) or 'ни одного'}. Нужны все четыре, не хватает:"]
        text += [f"  {r}: {x['model_key']}, сид обучения {x['seed']}, {x['n_samples']} ответов"
                 for r, x in cfg["runs"].items() if r in missing]
        if rejected:
            text += ["Не подошли:", *(f"  {x}" for x in rejected)]
        raise SystemExit("\n".join(text))
    for x in rejected:
        print(f"Пропущено: {x}")
    roles = list(cfg["runs"])
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            if info[a]["gen_seed"] == info[b]["gen_seed"]:
                raise SystemExit(f"У {a} и {b} одинаковый gen_seed {info[a]['gen_seed']}: их ответы зависимы")
            for s in SPLITS:
                name = f"parsed_answers_{s}.jsonl"
                if info[a]["sha256"][name] == info[b]["sha256"][name]:
                    raise SystemExit(f"У {a} и {b} одинаковые ответы на {s}: один запуск скопирован вместо другого")
    check_same_recipe({r: found[r] for r in roles}, cfg)
    return {r: found[r] for r in roles}, {r: info[r] for r in roles}


def load_answers(files: RunFiles, split: str, n_samples: int, gold_records: list[dict]) -> list[dict[str, list[tuple]]]:
    """Ответы по номерам 0…n-1: порядок задаёт поле sample, а не порядок строк в файле."""
    text = {r["ID"]: r["Text"].lower() for r in gold_records}
    rows: dict[tuple, list[tuple]] = {}
    for line in files.read(f"parsed_answers_{split}.jsonl").decode("utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        key, tuples = (row["id"], row["sample"]), [tuple(t) for t in row["tuples"]]
        if key in rows:
            raise SystemExit(f"{files.path.name}, {split}: ответ {key} повторяется")
        bad = [t for t in tuples if any(x.lower() not in text.get(row["id"], "") for x in t[:-2])]
        if row["id"] in text and bad:
            raise SystemExit(f"{files.path.name}, {split}: неточная цитата не удалена: {row['id']}, {bad[0]}")
        rows[key] = tuples
    wanted = {(i, k) for i in text for k in range(n_samples)}
    if rows.keys() != wanted:
        raise SystemExit(f"{files.path.name}, {split}: не хватает ответов {len(wanted - rows.keys())}, "
                         f"лишних {len(rows.keys() - wanted)}")
    return [{i: rows[i, k] for i in text} for k in range(n_samples)]


# ---------- Системы ----------
def build_system(members: dict[str, int], answers: dict[str, list[dict]], ignore_case: bool = True) -> dict[str, list[tuple]]:
    """Голосование первых k ответов каждой модели, порог — строгое большинство, VA обрезаны до [1, 9]."""
    pool = [a for model, k in members.items() for a in answers[model][:k]]
    if len(pool) != sum(members.values()):
        raise ValueError(f"Ответов меньше, чем нужно системе {members}")
    return vote_pool(pool, ignore_case)


def vote_pool(pool: list[dict], ignore_case: bool = True) -> dict[str, list[tuple]]:
    """Голосование заданного набора ответов, порог — строгое большинство, VA обрезаны до [1, 9]."""
    return clip_va({sid: vote([a[sid] for a in pool], len(pool) // 2 + 1, ignore_case=ignore_case) for sid in pool[0]})


def shift_passes(b: float, se: float, ratio: float) -> bool:
    return abs(b) > ratio * se


def loo_shifted(pred: dict, gold: dict) -> dict:
    """Сдвиг, где b для каждого отзыва оценена по остальным отзывам."""
    out = {}
    for r in dict.fromkeys(map(review_id, gold)):
        rest = {s: g for s, g in gold.items() if review_id(s) != r}
        b = estimate_arousal_shift({s: pred[s] for s in rest}, rest, 2, n_boot=100)["b"]  # погрешность здесь не нужна
        out.update(apply_arousal_shift({s: pred[s] for s in gold if review_id(s) == r}, b))
    return out


# ---------- Бутстрэп ----------
def boot_cf1(counts: np.ndarray, w: np.ndarray) -> np.ndarray:
    """cF1 системы на каждой бутстрэп-выборке отзывов; w одни и те же для всех систем, поэтому разности парные."""
    return 2 * (w @ counts[:, 0]) / np.maximum(w @ (counts[:, 1] + counts[:, 2]), 1)


def boot_cf1_shifted(pred: dict, gold: dict, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """То же со сдвигом, своим в каждой выборке: b[i] пересчитана по i-й выборке отзывов dev."""
    index = {r: i for i, r in enumerate(dict.fromkeys(map(review_id, gold)))}
    pairs = [(index[review_id(s)], p[-2], p[-1], q[-2], q[-1]) for s, g in gold.items() for p, q in matched_pairs(pred[s], g)]
    rev, v, a, gold_v, gold_a = np.array(pairs).T
    rev, v = rev.astype(int), np.round(v, 2)
    counts = review_counts(pred, gold)
    tp = np.empty(len(w))
    for i in range(0, len(w), 500):
        sl = slice(i, i + 500)
        shifted = np.round(np.clip(a - b[sl, None], 1, 9), 2)
        tp[sl] = (w[sl][:, rev] * np.maximum(0, 1 - np.hypot(v - gold_v, shifted - gold_a) / D_MAX)).sum(axis=1)
    return 2 * tp / np.maximum(w @ (counts[:, 1] + counts[:, 2]), 1)


def interval(x: np.ndarray) -> dict:
    lo, hi = np.quantile(x, [0.025, 0.975])
    return {"ci_low": float(lo), "ci_high": float(hi)}


class Scores:
    """cF1 систем в одном состоянии (без сдвига или со сдвигом): точное значение и бутстрэп-выборки."""

    def __init__(self, point: dict[str, float], boot: dict[str, np.ndarray]):
        self.point, self.boot = point, boot

    def mean(self, names: list[str]) -> tuple[float, np.ndarray]:
        """Среднее по системам; в бутстрэпе усредняем внутри каждой выборки."""
        return float(np.mean([self.point[n] for n in names])), np.mean([self.boot[n] for n in names], axis=0)

    def value(self, names: list[str]) -> dict:
        point, boot = self.mean(names)
        return {"cF1": point, **interval(boot)}


def difference(new: Scores, new_names: list[str], base: Scores, base_names: list[str]) -> dict:
    (p, x), (q, y) = new.mean(new_names), base.mean(base_names)
    return {"new": p, "base": q, "diff": p - q, **interval(x - y)}


def comparisons(cfg: dict, states: dict[str, tuple[Scores, Scores]]) -> list[dict]:
    """(в) против (б), (а) и одиночных Mistral: среднее по главным парам и каждая пара отдельно. Затем (б) против (а) и одиночных."""
    def mistral(pair):
        return next(m for m in cfg["systems"][pair] if cfg["runs"][m]["model_key"].startswith("mistral"))
    def compare(new, bases):
        return [{"new": new, "base": base, "kind": kind,
                 **{s: difference(a, new, b, base) for s, (a, b) in states.items()}} for kind, base in bases.items()]
    rows = []
    for new in (cfg["main_pairs"], *([p] for p in cfg["main_pairs"] + cfg["extra_pairs"])):
        rows += compare(new, {"two_mistral": [cfg["two_mistral"]], "mistral_30": [f"{mistral(p)}x30" for p in new],
                              "mistral_15": [mistral(p) for p in new]})
    singles = list(cfg["systems"][cfg["two_mistral"]])
    return rows + compare([cfg["two_mistral"]], {"mistral_30": [f"{m}x30" for m in singles], "mistral_15": singles})


def polarity_diagnostic(before: dict, after: dict, gold: dict) -> dict:
    """Совпавшие с gold пары отдельно при valence gold ≥ 5 и < 5: ошибка arousal и качество VA до и после сдвига."""
    def measure(pred, positive):
        pairs = [(p, q) for s, g in gold.items() for p, q in matched_pairs(pred[s], g) if (q[-2] >= 5) is positive]
        if not pairs:
            return 0, None
        return len(pairs), {"arousal_error": float(np.mean([p[-1] - q[-1] for p, q in pairs])),
                            "va_quality": float(np.mean([va_quality(p, q) for p, q in pairs]))}
    out = {}
    for name, positive in (("positive", True), ("negative", False)):
        (n, x), (_, y) = measure(before, positive), measure(after, positive)  # сдвиг не меняет состав пар
        out[name] = {"n_pairs": n, "without_shift": x, "final": y}
    return out


# ---------- Диагностика после test, не для выбора ----------
NOISE_DRAWS = 200  # случайных выборок по 15 из 30 ответов Mistral для каждой главной пары
NOISE_SEED = 2028
ALT_SAMPLES = tuple(range(15, 30))  # вторые 15 ответов Mistral


def polarity_worse(before: dict, after: dict, gold: dict) -> dict:
    """Сколько совпавших пар после сдвига потеряли в качестве VA, отдельно при valence gold ≥ 5 и < 5."""
    out = {name: {"n_pairs": 0, "n_worse": 0} for name in ("positive", "negative")}
    for s, g in gold.items():
        for (p, q), (p2, q2) in zip(matched_pairs(before[s], g), matched_pairs(after[s], g), strict=True):
            if q != q2 or p[:-2] != p2[:-2]:
                raise ValueError(f"{s}: сдвиг изменил состав совпавших пар")
            x = out["positive" if q[-2] >= 5 else "negative"]
            x["n_pairs"] += 1
            x["n_worse"] += va_quality(p2, q) < va_quality(p, q) - 1e-12
    for x in out.values():
        x["share_worse"] = x["n_worse"] / x["n_pairs"] if x["n_pairs"] else None
    return out


def subset_system(mistral: list[dict], gemma: list[dict], samples, dev_gold: dict, test_gold: dict, cfg: dict) -> dict:
    """Пара из ответов Mistral с номерами samples и первых 15 ответов Gemma; b и решение о сдвиге по dev, как в главном правиле.

    mistral и gemma — {"dev": ответы, "test": ответы} одной модели.
    """
    k = cfg["systems"][cfg["main_pairs"][0]]
    n_gemma = next(v for m, v in k.items() if cfg["runs"][m]["model_key"].startswith("gemma"))
    preds = {s: vote_pool([mistral[s][i] for i in samples] + gemma[s][:n_gemma]) for s in SPLITS}
    e = estimate_arousal_shift(preds["dev"], dev_gold, cfg["subtask"], n_boot=cfg["n_boot"], seed=cfg["bootstrap_seed_dev"])
    apply = shift_passes(e["b"], e["se"], cfg["shift_min_se_ratio"])
    fixed = apply_arousal_shift(preds["test"], e["b"]) if apply else preds["test"]
    return {"b": e["b"], "se": e["se"], "apply": apply, "preds": {**preds, "test_shifted": fixed},
            "without_shift": fast_cf1(preds["test"], test_gold), "final": fast_cf1(fixed, test_gold)}


def summary(x) -> dict:
    x = np.asarray(x, dtype=float)
    lo, hi = np.quantile(x, [0.025, 0.975])
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "p2_5": float(lo), "p97_5": float(hi)}


def generation_noise(answers: dict[str, dict], pairs: list[str], dev_gold: dict, test_gold: dict, cfg: dict,
                     draws: int = NOISE_DRAWS, seed: int = NOISE_SEED) -> dict:
    """Для каждой пары draws случайных выборок по 15 из всех ответов Mistral, Gemma — первые 15.

    answers[model] = {"dev": ответы, "test": ответы}. Выборки пар независимы: у каждой пары свой генератор.
    """
    out = {"draws": draws, "seed": seed, "pairs": {}}
    for i, pair in enumerate(pairs):
        m, g = (next(x for x in cfg["systems"][pair] if cfg["runs"][x]["model_key"].startswith(f)) for f in ("mistral", "gemma"))
        k, n = cfg["systems"][pair][m], len(answers[m]["test"])
        rng = np.random.default_rng([seed, i])
        rows = [subset_system(answers[m], answers[g], sorted(rng.choice(n, k, replace=False).tolist()), dev_gold, test_gold, cfg)
                for _ in range(draws)]
        out["pairs"][pair] = {state: [r[state] for r in rows] for state in ("without_shift", "final", "b")}
        out["pairs"][pair]["n_shift_applied"] = sum(r["apply"] for r in rows)
    for pair, x in out["pairs"].items():
        x["summary"] = {s: summary(x[s]) for s in ("without_shift", "final")}
    out["mean_of_pairs"] = {s: summary(np.mean([out["pairs"][p][s] for p in pairs], axis=0)) for s in ("without_shift", "final")}
    return out


# ---------- Решения по dev ----------
def gemma_rejected(diffs: list[dict]) -> bool:
    """Отказ, только если у каждой главной пары 95% интервал разности (в) − (б) целиком ниже нуля."""
    return all(d["ci_high"] < 0 for d in diffs)


def decide(cfg: dict, preds: dict[str, dict], gold: dict) -> dict:
    """Всё, что выбирается: константы, применять ли их, оставить ли Gemma. Плюс замеры на dev."""
    n_boot, seed = cfg["n_boot"], cfg["bootstrap_seed_dev"]
    shifts, systems, loo = {}, {}, {}
    for name, p in preds.items():
        e = estimate_arousal_shift(p, gold, cfg["subtask"], n_boot=n_boot, seed=seed)
        shifts[name] = {**e, "apply": shift_passes(e["b"], e["se"], cfg["shift_min_se_ratio"])}
        loo[name] = loo_shifted(p, gold)
    w = review_weights(len(set(map(review_id, gold))), n_boot, seed)

    def scores(ps):
        return Scores({n: fast_cf1(p, gold) for n, p in ps.items()}, {n: boot_cf1(review_counts(p, gold), w) for n, p in ps.items()})
    raw, shifted = scores(preds), scores(loo)
    final = scores({n: loo[n] if shifts[n]["apply"] else preds[n] for n in preds})
    for n in preds:
        systems[n] = {"without_shift": raw.value([n]), "shift_leave_one_review_out": shifted.value([n]),
                      "shift_gain": difference(shifted, [n], raw, [n])}
    rows = comparisons(cfg, {"without_shift": (raw, raw)})
    gemma = {p: next(r["without_shift"] for r in rows if r["new"] == [p] and r["kind"] == "two_mistral") for p in cfg["main_pairs"]}
    rejected = gemma_rejected(list(gemma.values()))
    main = [cfg["two_mistral"]] if rejected else cfg["main_pairs"]
    return rounded({
        "arousal_shift": shifts, "gemma": {"rejected": rejected, "mix_minus_two_mistral": gemma}, "main_systems": main,
        "dev": {"systems": systems, "comparisons": rows,
                "main": {"without_shift": raw.value(main), "final_leave_one_review_out": final.value(main),
                         "shift_gain": difference(final, main, raw, main)}}})


def rounded(x):
    """Числа до 8 знаков: оценщик складывает в порядке обхода множества, и последние знаки меняются от запуска к запуску."""
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 8) if isinstance(x, float) else x


def same(a, b) -> bool:
    """Совпадение решений; у чисел допускается погрешность другой машины."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if type(a) is float and type(b) is float:
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-7)
    return type(a) is type(b) and a == b


# ---------- Шаги ----------
class Experiment:
    def __init__(self, cfg: dict, runs_dir: Path):
        self.cfg = cfg
        self.official = ROOT / cfg["official_repo"]
        commit = subprocess.run(["git", "-C", str(self.official), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if commit != cfg["official_commit"]:
            raise SystemExit(f"{self.official}: коммит {commit or 'неизвестен'}, нужен {cfg['official_commit']}")
        self.files, runs = find_runs(runs_dir, cfg)
        self.alt_preds: dict[str, dict] = {}
        self.inputs = {"config_sha256": config_sha(cfg), "official_commit": commit, "runs": runs}

    def load(self, split: str) -> tuple[list[dict], dict, dict]:
        """Записи gold, gold в кортежах и ответы моделей на одной части данных."""
        c = self.cfg
        records = load_gold(self.official / "task-dataset" / "track_a", c["subtask"], c["lang"], c["domain"], split)
        if len(records) != c["n_sentences"][split]:
            raise SystemExit(f"{split}: в gold {len(records)} предложений, ожидалось {c['n_sentences'][split]}")
        answers = {m: load_answers(f, split, c["runs"][m]["n_samples"], records) for m, f in self.files.items()}
        return records, records_to_dict(records, c["subtask"]), answers

    def build(self, answers: dict, **kw) -> dict[str, dict]:
        return {name: build_system(members, answers, **kw) for name, members in self.cfg["systems"].items()}

    def official_score(self, pred: dict, records: list[dict], gold: dict) -> dict:
        t = self.cfg["subtask"]
        res = score(to_records(pred, t), records, t, self.official / "evaluation_script" / "metrics_subtask_1_2_3.py")
        if abs(res["cF1"] - fast_cf1(pred, gold)) > 1e-9:
            raise SystemExit("Быстрая cF1 разошлась с официальной")
        return res

    def dev(self) -> dict:
        records, gold, answers = self.load("dev")
        preds = self.build(answers)
        decisions = decide(self.cfg, preds, gold)
        for name, p in preds.items():  # сверка быстрой cF1 с официальным оценщиком
            self.official_score(p, records, gold)
        return {"inputs": self.inputs, **decisions}

    def test(self, decisions: dict) -> tuple[dict, dict[str, dict]]:
        """Метрики и предсказания. Решения берутся из decisions; по dev они только сверяются."""
        c = self.cfg
        if decisions.get("inputs") != self.inputs:
            raise SystemExit("decisions.json получен по другим входным файлам или с другим config.json:\n"
                             + "\n".join(changed(decisions.get("inputs", {}), self.inputs)))
        _, dev_gold, dev_answers = self.load("dev")
        dev_preds = self.build(dev_answers)
        if not same({k: v for k, v in decisions.items() if k != "inputs"}, decide(c, dev_preds, dev_gold)):
            raise SystemExit("decisions.json не совпадает с расчётом по тем же ответам dev: файл правили руками "
                             "или после шага dev изменился код")
        shifts = decisions["arousal_shift"]
        records, gold, answers = self.load("test")
        raw = self.build(answers)
        cased = self.build(answers, ignore_case=False)
        fixed = {n: apply_arousal_shift(p, shifts[n]["b"]) if shifts[n]["apply"] else p for n, p in raw.items()}
        official = {state: {n: self.official_score(p, records, gold) for n, p in ps.items()}
                    for state, ps in (("without_shift", raw), ("final", fixed), ("case_sensitive", cased))}

        w = review_weights(len(set(map(review_id, gold))), c["n_boot"], c["bootstrap_seed_test"])
        point = {s: {n: r["cF1"] for n, r in x.items()} for s, x in official.items()}
        raw_boot = {n: boot_cf1(review_counts(p, gold), w) for n, p in raw.items()}
        joint_boot = {}
        for n, p in raw.items():
            if not shifts[n]["apply"]:
                joint_boot[n] = raw_boot[n]
                continue
            b = bootstrap_arousal_shift(dev_preds[n], dev_gold, c["subtask"], n_boot=c["n_boot"], seed=c["bootstrap_seed_dev"])
            if len(b) != c["n_boot"]:
                raise SystemExit(f"{n}: в части выборок dev нет совпавших пар, погрешность b не оценить")
            joint_boot[n] = boot_cf1_shifted(p, gold, w, b)
        without = Scores(point["without_shift"], raw_boot)
        final = Scores(point["final"], joint_boot)
        final_fixed_b = Scores(point["final"], {n: boot_cf1(review_counts(p, gold), w) for n, p in fixed.items()})

        def gain(names):
            return {**difference(final, names, without, names),
                    "fixed_b": {k: v for k, v in difference(final_fixed_b, names, without, names).items() if k.startswith("ci_")}}
        main = decisions["main_systems"]
        metrics = rounded({
            "config": c, "inputs": self.inputs,
            "decisions": {k: decisions[k] for k in ("arousal_shift", "gemma", "main_systems")}, "dev": decisions["dev"],
            "test": {
                "main": {"without_shift": without.value(main), "final": final.value(main), "shift_gain": gain(main)},
                "main_by_gold_polarity": {n: polarity_diagnostic(raw[n], fixed[n], gold) for n in main},
                "systems": {n: {"without_shift": {**official["without_shift"][n], **without.value([n])},
                                "final": {**official["final"][n], **final.value([n])},
                                "shift_gain": gain([n]) if shifts[n]["apply"] else None,
                                "n_pred": sum(map(len, raw[n].values())),
                                "case_sensitive_without_shift_cF1": point["case_sensitive"][n]} for n in raw},
                "comparisons": comparisons(c, {"without_shift": (without, without), "final": (final, final),
                                               "final_vs_base_without_shift": (final, without)})},
            "post_test_diagnostics": self.diagnostics(main, raw, fixed, gold, records, dev_gold, dev_answers, answers, point)})
        out = {f"dev_{n}": p for n, p in dev_preds.items()}
        out |= {f"test_{n}": p for n, p in raw.items()}
        out |= {f"test_{n}_shifted": p for n, p in fixed.items() if shifts[n]["apply"]}
        out |= self.alt_preds
        return metrics, out

    def diagnostics(self, main, raw, fixed, gold, records, dev_gold, dev_answers, answers, point) -> dict:
        """После test, ничего не выбирает: доля пар, где сдвиг ухудшил VA, вторые 15 ответов Mistral, шум генерации."""
        c, pairs = self.cfg, self.cfg["main_pairs"]
        both = {m: {"dev": dev_answers[m], "test": answers[m]} for m in answers}
        alt, self.alt_preds = {}, {}
        for pair in pairs:
            m, g = (next(x for x in c["systems"][pair] if c["runs"][x]["model_key"].startswith(f)) for f in ("mistral", "gemma"))
            r = subset_system(both[m], both[g], ALT_SAMPLES, dev_gold, gold, c)
            name = f"{m}s{ALT_SAMPLES[0]}-{ALT_SAMPLES[-1]}+{g}"
            official = {s: self.official_score(r["preds"][k], records, gold)["cF1"]
                        for s, k in (("without_shift", "test"), ("final", "test_shifted"))}
            alt[pair] = {"name": name, "b": r["b"], "se": r["se"], "apply": r["apply"], **official,
                         "minus_main": {s: official[s] - point[s][pair] for s in official}}
            self.alt_preds |= {f"diag_dev_{name}": r["preds"]["dev"], f"diag_test_{name}": r["preds"]["test"]}
            if r["apply"]:
                self.alt_preds[f"diag_test_{name}_shifted"] = r["preds"]["test_shifted"]
        alt_mean = {s: float(np.mean([alt[p][s] for p in pairs])) for s in ("without_shift", "final")}
        all_pairs = pairs + c["extra_pairs"]
        return {
            "polarity_va_worse": {n: polarity_worse(raw[n], fixed[n], gold) for n in main},
            "mistral_samples_15_29": {"samples": list(ALT_SAMPLES), "pairs": alt, "mean_of_pairs": {
                **alt_mean, "minus_main": {s: alt_mean[s] - float(np.mean([point[s][p] for p in pairs])) for s in alt_mean}}},
            "generation_noise": generation_noise(both, pairs, dev_gold, gold, c),
            "four_pairs_sd": {s: float(np.std([point[s][p] for p in all_pairs], ddof=1)) for s in ("without_shift", "final")}}


def changed(old, new, path: str = "") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        return [x for k in sorted(old.keys() | new.keys()) for x in changed(old.get(k), new.get(k), f"{path}/{k}")]
    return [] if old == new else [f"  {path.lstrip('/')}: было {old!r}, стало {new!r}"]


# ---------- Отчёт ----------
def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def val(r: dict) -> str:
    return f"{pct(r['cF1'])} [{pct(r['ci_low'])}; {pct(r['ci_high'])}]"


def dif(r: dict) -> str:
    return f"{100 * r['diff']:+.2f} [{100 * r['ci_low']:+.2f}; {100 * r['ci_high']:+.2f}]"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def title(names: list[str]) -> str:
    return names[0] if len(names) == 1 else "среднее " + " и ".join(names)


def shift_cell(s: dict) -> str:
    return "да" if s["apply"] else "нет"


def shift_note(main: list[str], shifts: dict) -> str:
    """Пусто, если сдвиг применён у всей главной системы."""
    applied = [n for n in main if shifts[n]["apply"]]
    if applied == main:
        return ""
    return f"сдвиг применён только у пары {', '.join(applied)}" if applied else "сдвиг по правилу не применяется"


def dev_main_line(main: list[str], shifts: dict, r: dict) -> str:
    note, start = shift_note(main, shifts), f"Главная система на dev, {title(main)}: {val(r['without_shift'])} без сдвига"
    if not any(shifts[n]["apply"] for n in main):
        return f"{start}, {note}."
    return (f"{start}, {val(r['final_leave_one_review_out'])} {f'в итоге: {note}' if note else 'со сдвигом'}, "
            "где `b` для каждого отзыва оценена без него.")


def polarity_table(by_system: dict, shifts: dict) -> list[str]:
    def row(names, group):
        cells = [by_system[n][group] for n in names]
        counts = " и ".join(str(x["n_pairs"]) for x in cells)

        def mean(state, key, form):
            if state == "final" and not any(shifts[n]["apply"] for n in names):
                return "не применяется"
            return form(np.mean([x[state][key] for x in cells])) if all(x["n_pairs"] for x in cells) else "—"
        return [title(names), {"positive": "≥ 5", "negative": "< 5"}[group], counts,
                *(mean(s, k, f) for k, f in (("arousal_error", "{:+.3f}".format), ("va_quality", pct)) for s in ("without_shift", "final"))]
    main = list(by_system)
    return table(["Система", "Valence gold", "Совпавших пар", "Ошибка arousal до", "Ошибка arousal после", "Качество VA до", "Качество VA после"],
                 [row(names, g) for names in ([main] if len(main) > 1 else []) + [[n] for n in main] for g in ("positive", "negative")])


def dev_tables(cfg: dict, d: dict) -> list[str]:
    """d — decisions.json или metrics.json: у обоих есть константы, решение о Gemma и замеры на dev."""
    dec = d.get("decisions", d)
    k, shifts = cfg["shift_min_se_ratio"], dec["arousal_shift"]
    L = table(["Система", "Голосов", "Порог", "cF1 без сдвига [95%]", "cF1 со сдвигом*", "Прирост от сдвига* [95%]", "b", "SE", "Пар",
               f"abs(b) > {k} SE"],
              [[n, v := sum(cfg["systems"][n].values()), v // 2 + 1, val(r["without_shift"]),
                pct(r["shift_leave_one_review_out"]["cF1"]), dif(r["shift_gain"]), f"{shifts[n]['b']:+.3f}",
                f"{shifts[n]['se']:.3f}", shifts[n]["n_pairs"], shift_cell(shifts[n])] for n, r in d["dev"]["systems"].items()])
    L += ["\\* Для каждого отзыва `b` оценена по остальным отзывам. На test идёт `b` по всему dev, столбец «b». "
          "Прирост показан и для систем, где сдвиг по правилу не применяется. Интервал прироста — без погрешности `b`.", "",
          "Решение о Gemma: разность «Mistral + Gemma» и двух Mistral на dev, без сдвига.", ""]
    L += table(["Пара", f"Пара − {cfg['two_mistral']} [95%]", "Интервал целиком ниже нуля"],
               [[p, dif(r), "да" if r["ci_high"] < 0 else "нет"] for p, r in dec["gemma"]["mix_minus_two_mistral"].items()])
    L += [("**От Gemma отказываемся:** интервал ниже нуля у обеих пар, главной системой становится " + cfg["two_mistral"] + "."
           if dec["gemma"]["rejected"] else "**Gemma остаётся:** отказ требует, чтобы интервал был ниже нуля у обеих пар."), ""]
    return L


def build_report(m: dict) -> str:
    c, t, dec = m["config"], m["test"], m["decisions"]
    main, shifts, best = dec["main_systems"], dec["arousal_shift"], t["main"]["final"]
    target = c["target_percent"]
    L = ["# 04. Голосование Mistral и Gemma, rus ST2", "",
         "Файл создаёт `run.py test`, руками не править. Правила: `plan.md`, решения по dev: `decisions.json`, все числа: `metrics.json`.",
         "cF1 в процентах, официальный оценщик без `--do_norm`. Интервалы 95%, парный бутстрэп по отзывам, "
         f"{c['n_boot']} выборок. M0, M1 — Mistral-24B с сидами обучения 0 и 1, G0, G1 — Gemma-27B. Все модели обучены только на train. "
         "`M0` — 15 ответов, `M0x30` — 30 ответов, `M0+G0` — по 15 ответов каждой.", "", "## Главный результат, test", ""]
    skipped = [n for n in main if not shifts[n]["apply"]]
    note = shift_note(main, shifts)
    name = f"Главная система, {note}" if note else "Главная система со сдвигом arousal"
    L += table(["Система", "cF1"],
               [[f"**{name}{':' if note else ','} {title(main)}**", f"**{val(best)}**"],
                [f"Она же без сдвига, {title(main)}", val(t["main"]["without_shift"])],
                *([source, f"{x:.2f}"] for source, x in c["references_percent"].items())])
    if skipped:
        L += [f"По правилу {c['shift_min_se_ratio']} SE сдвиг не применяется у {', '.join(skipped)}: там в среднее входит результат без сдвига.", ""]
    if dec["gemma"]["rejected"]:
        L += ["От Gemma отказались по dev, поэтому главная система — две Mistral, и она одна, без второй пары.", ""]
    L += ["Интервал учитывает выборку test и погрешность `b`, но не разброс между обучениями (два сида на модель).", "",
          "Параметры эксперимента 04 по test не выбирались. Но схема (Mistral, смесь с Gemma, сдвиг arousal) появилась со знанием test: "
          "Mistral выбрана по test-таблице авторов, эксперименты 01 и 02 показали на test прирост смеси и завышение arousal. "
          "cF1 отдельных моделей на test ноутбуки 03 вывели до шага dev.", ""]
    L += pai_lines(c, t, main, best, target)
    L += ["## Все системы, test", ""]
    L += table(["Система", "Голосов", "Без сдвига [95%]", "Со сдвигом [95%]", "b (dev)", "cPrec", "cRec", "Кортежей",
                "Справка: с учётом регистра, без сдвига"],
               [[n, sum(c["systems"][n].values()), val(r["without_shift"]),
                 val(r["final"]) if shifts[n]["apply"] else "не применяется",
                 f"{shifts[n]['b']:+.3f}", pct(r["final"]["cPrecision"]), pct(r["final"]["cRecall"]), r["n_pred"],
                 pct(r["case_sensitive_without_shift_cF1"])] for n, r in t["systems"].items()])
    pairs = c["main_pairs"] + c["extra_pairs"]

    def spread(names, state):
        x = [100 * t["systems"][n][state]["cF1"] for n in names]
        return f"{min(x):.2f}–{max(x):.2f}"
    L += ["cPrec и cRec — для варианта, который идёт в итог (со сдвигом, если он применяется).",
          f"Разброс по четырём парам Mistral + Gemma: без сдвига {spread(pairs, 'without_shift')}, в итоге {spread(pairs, 'final')}. "
          f"Между сидами обучения без сдвига: Mistral {spread(['M0', 'M1'], 'without_shift')}, Gemma {spread(['G0', 'G1'], 'without_shift')}.", "",
          "## Сравнения, test", "",
          "Разность в пунктах cF1. Средние считаются внутри каждой бутстрэп-выборки. Интервалы со сдвигом учитывают погрешность `b`.", ""]
    kinds = {"two_mistral": "(б) две Mistral по 15", "mistral_30": "(а) 30 ответов одной Mistral", "mistral_15": "15 ответов одной Mistral"}
    L += table(["Система", "С чем сравниваем", "Обе без сдвига", "Обе со сдвигом", "Первая со сдвигом, вторая без"],
               [[("(б) " if r["new"] == [c["two_mistral"]] else "(в) ") + title(r["new"]), f"{kinds[r['kind']]}: {title(r['base'])}", dif(r["without_shift"]), dif(r["final"]),
                 dif(r["final_vs_base_without_shift"])] for r in t["comparisons"]])
    L += mix_vs_two_mistral_lines(c, t, dec)
    L += ["Если интервал включает ноль, улучшение не доказано. «Со сдвигом» значит «по решению из `decisions.json`»: у системы, где "
          "правило не выполнено, сдвига нет.", "", "## Сдвиг arousal против его отсутствия, test", ""]

    def fixed(g):
        return f"[{100 * g['fixed_b']['ci_low']:+.2f}; {100 * g['fixed_b']['ci_high']:+.2f}]"
    rows = [[f"**главная: {title(main)}**" + (f", {note}" if note and skipped != main else ""),
             t["main"]["shift_gain"] if skipped != main else None]] + [[n, r["shift_gain"]] for n, r in t["systems"].items()]
    L += table(["Система", "До", "После", "Прирост [95%, с погрешностью b]", "95% при фиксированной b"],
               [[n, pct(g["base"]), pct(g["new"]), dif(g), fixed(g)] if g else [n, "—", "—", "не применяется", "—"] for n, g in rows])
    L += ["В интервале с погрешностью `b` в каждой выборке заново берутся отзывы dev (по ним пересчитывается `b`) и, независимо, отзывы test.", "",
          "### По полярности gold: диагностика, не для выбора", "",
          "Главная система на test, только пары, совпавшие с gold. Ошибка arousal — среднее «предсказание − gold», качество VA — "
          "среднее `1 − расстояние / √128` в процентах. Одна `b` на все аспекты может помогать позитивным и вредить негативным.", ""]
    L += polarity_table({n: t["main_by_gold_polarity"][n] for n in main}, shifts)
    L += polarity_lines(main, t["main_by_gold_polarity"], m["post_test_diagnostics"]["polarity_va_worse"], shifts)
    L += diagnostics_lines(c, m["post_test_diagnostics"])
    L += ["## Замеры и решения на dev", ""]
    L += [dev_main_line(main, shifts, m["dev"]["main"]), ""]
    L += dev_tables(c, m)
    used = [shifts[n] for n in main]
    L += ["## Ограничения", "",
          f"- `b` оценена по {c['n_sentences']['dev']} предложениям dev: у {'пар ' + ' и '.join(main) if len(main) > 1 else main[0]} это "
          f"{' и '.join(str(x['n_pairs']) for x in used)} совпавших с gold пар из {' и '.join(str(x['n_reviews']) for x in used)} отзывов. "
          "Правило проверяет, что сдвиг есть на dev, а не что на test он такой же.",
          "- Gemma генерировала dev и test с разными параметрами vLLM (gpu_memory_utilization 0.95 → 0.98, max_num_seqs 4 → 32, "
          "max_num_batched_tokens 8192). Это влияет только на скорость, сид задан для каждого запроса, следов систематического сдвига нет: "
          "статистика ответов меняется от dev к test так же, как у Mistral.",
          (f"- Главная система одна, {title(main)}: оба обучения Mistral уже входят в неё, поэтому её разброс между обучениями не оценить."
           if dec["gemma"]["rejected"] else
           "- Две главные пары — это два обучения каждой модели, разброс между обучениями по ним виден грубо."),
          "- Mistral попала в план по опубликованной test-таблице авторов, то есть выбор модели не свободен от test. "
          "Идея сдвига появилась, когда средние VA по test уже встречались нам в конспектах.",
          "- Опубликованная Mistral и эксперимент 02 обучены на train+dev и голосовали с учётом регистра, наши модели dev не видели.", ""]
    return "\n".join(L)


def pai_lines(c: dict, t: dict, main: list[str], best: dict, target: float) -> list[str]:
    """Разница с PAI: результат после соревнования, размер системы, запас без сдвига и по отдельным парам."""
    pairs = c["main_pairs"] + c["extra_pairs"]
    raw = {p: 100 * t["systems"][p]["without_shift"]["cF1"] for p in pairs}
    fin = {p: 100 * t["systems"][p]["final"]["cF1"] for p in pairs}
    worst = min(raw, key=raw.get)
    votes = sum(c["systems"][main[0]].values())
    above = sum(x > target for x in fin.values())
    return [f"Результат {'лучше' if 100 * best['cF1'] > target else 'не лучше'} опубликованного значения PAI "
            f"({100 * best['cF1'] - target:+.2f} пункта); это не «значимо лучше»: предсказаний PAI у нас нет, значимость не проверить. "
            f"Результат получен после соревнования. Размер системы: Mistral-24B + Gemma-27B в 4 битах, {votes} ответов на предложение. "
            f"Без сдвига {100 * t['main']['without_shift']['cF1'] - target:+.2f} к PAI, в худшей паре без сдвига "
            f"({worst}) {raw[worst] - target:+.2f}; со сдвигом выше PAI {above} из {len(pairs)} пар "
            f"({min(fin.values()):.2f}–{max(fin.values()):.2f}).", ""]


def mix_vs_two_mistral_lines(c: dict, t: dict, dec: dict) -> list[str]:
    """(в) − (б) со сдвигом: где интервал выше нуля."""
    if dec["gemma"]["rejected"]:
        return []
    rows = {tuple(r["new"]): r for r in t["comparisons"] if r["kind"] == "two_mistral"}
    mean = rows[tuple(c["main_pairs"])]["final"]
    pos = [p for p in c["main_pairs"] if rows[(p,)]["final"]["ci_low"] > 0]
    where = (f"выше нуля только у {', '.join(pos)}" if 0 < len(pos) < len(c["main_pairs"])
             else "выше нуля у обеих пар" if pos else "ни у одной пары не выше нуля")
    inside = "включает ноль" if mean["ci_low"] <= 0 <= mean["ci_high"] else "не включает ноль"
    return [f"(в) − (б) на грани: со сдвигом интервал среднего {dif(mean)} {inside}, по отдельным главным парам интервал {where}. "
            "Вывод «помогает именно другая модель» предварительный.", ""]


def polarity_lines(main: list[str], by_system: dict, worse: dict, shifts: dict) -> list[str]:
    """Короткий вывод под таблицей полярности по фактическим числам."""
    if not any(shifts[n]["apply"] for n in main) or any(n not in worse for n in main):
        return []

    def change(group):
        return float(np.mean([by_system[n][group]["final"]["va_quality"] - by_system[n][group]["without_shift"]["va_quality"]
                              for n in main if by_system[n][group]["n_pairs"]]))
    share = {g: [worse[n][g]["share_worse"] for n in main if worse[n][g]["share_worse"] is not None] for g in ("positive", "negative")}
    cells = {g: " и ".join(f"{100 * x:.0f}%" for x in share[g]) for g in share}
    return [f"Качество VA после сдвига меняется в среднем на {100 * change('positive'):+.2f} пункта у позитивных пар и на "
            f"{100 * change('negative'):+.2f} у негативных: прирост почти целиком от позитивных аспектов. "
            f"Доля совпавших пар, у которых качество VA упало ({title(main)}): позитивные {cells['positive']}, негативные {cells['negative']}. "
            "Негативным в сумме сдвиг не вредит, но заметной их доле становится хуже.", ""]


def diagnostics_lines(c: dict, d: dict) -> list[str]:
    alt, noise, sd4 = d["mistral_samples_15_29"], d["generation_noise"], d["four_pairs_sd"]
    pairs = c["main_pairs"]
    L = ["## Диагностика после test, не для выбора", "",
         "Ничего в главном результате не меняет. Gemma везде — те же первые 15 ответов (больше у неё нет), порог 16.", "",
         f"### Ответы Mistral с номерами {alt['samples'][0]}–{alt['samples'][-1]} вместо 0–14", "",
         "Сдвиг по тому же правилу: `b` и правило 3 SE по dev для этой системы.", ""]
    rows = [[f"{x['name']} (вместо {p})", f"{x['b']:+.3f}", "да" if x["apply"] else "нет", pct(x["without_shift"]), pct(x["final"]),
             f"{100 * x['minus_main']['without_shift']:+.2f}", f"{100 * x['minus_main']['final']:+.2f}"] for p, x in alt["pairs"].items()]
    mm = alt["mean_of_pairs"]
    rows.append(["среднее", "", "", pct(mm["without_shift"]), pct(mm["final"]),
                 f"{100 * mm['minus_main']['without_shift']:+.2f}", f"{100 * mm['minus_main']['final']:+.2f}"])
    L += table(["Система", "b (dev)", "Сдвиг", "Без сдвига", "Со сдвигом", "− главная, без сдвига", "− главная, со сдвигом"], rows)

    def cell(x):
        return f"{pct(x['mean'])} ± {100 * x['sd']:.2f} [{pct(x['p2_5'])}; {pct(x['p97_5'])}]"
    L += ["### Шум генерации", "",
          f"Для каждой главной пары {noise['draws']} случайных выборок по 15 из 30 ответов Mistral (сид {noise['seed']}, выборки пар "
          "независимы), Gemma — первые 15. Со сдвигом `b` и правило пересчитаны по dev для каждой выборки. "
          "Ячейка: среднее ± SD [2.5; 97.5 процентили].", ""]
    rows = [[p, cell(x["summary"]["without_shift"]), cell(x["summary"]["final"]), f"{x['n_shift_applied']} из {noise['draws']}"]
            for p, x in noise["pairs"].items()]
    rows.append(["среднее двух пар", cell(noise["mean_of_pairs"]["without_shift"]), cell(noise["mean_of_pairs"]["final"]), ""])
    L += table(["Система", "cF1 без сдвига", "cF1 со сдвигом", "Сдвиг применён"], rows)
    gen = {s: float(np.mean([noise["pairs"][p]["summary"][s]["sd"] for p in pairs])) for s in sd4}
    share = {s: min(1.0, gen[s] ** 2 / sd4[s] ** 2) if sd4[s] else None for s in sd4}
    L += [f"SD четырёх пар Mistral + Gemma (разные сиды обучения): без сдвига {100 * sd4['without_shift']:.2f}, со сдвигом "
          f"{100 * sd4['final']:.2f}. SD от генерации внутри пары, в среднем по главным парам: {100 * gen['without_shift']:.2f} и "
          f"{100 * gen['final']:.2f}. Выборки пересекаются по ответам (из 30 берутся 15), поэтому SD занижена; шум генерации Gemma "
          "не учтён вовсе.", "",
          f"Случайность генерации половины ответов (Mistral) объясняет около {100 * share['without_shift']:.0f}% дисперсии между парами "
          f"без сдвига и {100 * share['final']:.0f}% со сдвигом; это нижняя оценка по указанным причинам, а четыре пары — оценка разброса "
          "грубая.", ""]
    return L


# ---------- Запуск ----------
def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=SPLITS)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--runs", type=Path, help="папка с архивами или папками запусков, по умолчанию runs_dir из config.json")
    parser.add_argument("--out", type=Path, default=HERE, help="куда писать результаты")
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    path = args.out / "decisions.json"
    if args.step == "test" and not path.is_file():
        raise SystemExit(f"Нет {path}: сначала выполните run.py dev. Без решений по dev test не считаем")
    exp = Experiment(cfg, args.runs or ROOT / cfg["runs_dir"])
    if args.step == "dev":
        text = dump(exp.dev())
        if path.is_file() and not same(json.loads(path.read_text(encoding="utf-8")), json.loads(text)):
            raise SystemExit(f"{path} уже есть и отличается от нового расчёта, не перезаписываю: решения фиксируются один раз. Если входы "
                             "заменены осознанно и test ещё не считали, удалите файл и повторите")
        args.out.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            path.write_text(text, encoding="utf-8")
        print("\n".join(dev_tables(cfg, json.loads(text))))
        print(f"Решения: {path}. Закоммитьте файл до шага test")
        return
    metrics, preds = exp.test(json.loads(path.read_text(encoding="utf-8")))
    report = build_report(metrics)
    folder = args.out / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.jsonl"):
        old.unlink()
    for name, p in preds.items():
        write_jsonl(folder / f"{name}.jsonl", to_records(p, cfg["subtask"]))
    (args.out / "metrics.json").write_text(dump(metrics), encoding="utf-8")
    (args.out / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
