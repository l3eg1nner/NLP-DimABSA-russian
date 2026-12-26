"""Анализ эксперимента 03 без GPU: воспроизводит числа из report.md.

Запуск из корня репозитория: .venv/bin/python experiments/03_mistral_gemma_train_only_st2/analysis.py
Читает runs/<запуск>/ и ноутбуки с выводами, пишет analysis.json рядом и печатает таблицы (около двух минут).
Основной замер — cF1 каждой модели при 15 ответах, порог 8, регистр важен. Остальное — диагностика, не для выбора.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT, RUNS_DIR = HERE.parents[1], HERE / "runs"
sys.path.insert(0, str(ROOT / "src"))

from dimabsa.bootstrap import bootstrap_diff_counts, review_counts, review_weights  # noqa: E402
from dimabsa.data import load_gold, read_jsonl, records_to_dict  # noqa: E402
from dimabsa.evaluate import fast_cf1, matched_pairs, score, to_records, va_quality  # noqa: E402
from dimabsa.voting import vote  # noqa: E402
from llm_sft.answers import request_seed  # noqa: E402
from llm_sft.parsing import clean_tuples, parse_answer  # noqa: E402

N_BOOT, SEED, N_SUBSETS = 10000, 2026, 100
SPLITS = ("dev", "test")
OFFICIAL, NCH = ROOT / "external/DimABSA2026", ROOT / "external/nchellwig-dimabsa"
SCRIPT = OFFICIAL / "evaluation_script/metrics_subtask_1_2_3.py"
EXP02_PRED = ROOT / "experiments/02_reproduce_mistral_st2/run_seed0/predictions_test.jsonl"
EXP04_METRICS = ROOT / "experiments/04_mistral_gemma_ensemble_st2/metrics.json"
NOTEBOOKS = [HERE / "notebook_gemma_mistral_seed0.ipynb", HERE / "notebook_gemma_mistral_seed1.ipynb"]
RUNS = {
    "M0": "mistral-small-3.2-24b_rus-restaurant_st2_train_only_seed0",
    "M1": "mistral-small-3.2-24b_rus-restaurant_st2_train_only_seed1",
    "G0": "gemma-3-27b_rus-restaurant_st2_train_only_seed0",
    "G1": "gemma-3-27b_rus-restaurant_st2_train_only_seed1",
}
GEN_SEED = {"M0": 100, "M1": 101, "G0": 200, "G1": 201}
STEPS, PER_EPOCH, LR, WARMUP = 390, 78, 2e-4, 5
# Хэши кода (src и requirements.txt): коммит 2c4a5e3 без правок и он же с правкой профиля Gemma для vLLM.
CODE_CLEAN = "2908c31674704191e4db53d89736cb5364de46b828694d7a2d22233eb4751dd0"
CODE_PATCHED = "1b2c19cdeea41d0b46e14264239bab25ea4efd03f721e8c9b57fce9c91b5ff13"
COMMIT = "2c4a5e32a7f74533c840375a86e8ee27fc7be0fb"
PUB_DIR = {"M": "unsloth_Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit", "G": "unsloth_gemma-3-27b-it-bnb-4bit"}

GOLD_REC = {s: load_gold(OFFICIAL / "task-dataset/track_a", 2, "rus", "restaurant", s) for s in SPLITS}
GOLD = {s: records_to_dict(r, 2) for s, r in GOLD_REC.items()}
TEXT = {s: {r["ID"]: r["Text"] for r in recs} for s, recs in GOLD_REC.items()}
pct = lambda x: round(100 * float(x), 2)


def jload(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- Загрузка и голосование ----------
def load_raw(role: str, split: str) -> dict:
    n = jload(RUNS_DIR / RUNS[role] / "config.json")["n_samples"]
    with gzip.open(RUNS_DIR / RUNS[role] / f"raw_answers_{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    out = {(r["id"], r["sample"]): r for r in rows}
    assert len(rows) == len(out) == len(GOLD[split]) * n, (role, split, len(rows))
    assert out.keys() == {(s, k) for s in GOLD[split] for k in range(n)}
    bad_seed = sum(r["seed"] != request_seed(GEN_SEED[role], split, s, k) for (s, k), r in out.items())
    assert bad_seed == 0, (role, split, bad_seed)
    return out


def parse_all(role: str, split: str, raw: dict) -> tuple[list[dict], dict]:
    """Разбор заново из сырых ответов и сверка с parsed_answers из архива."""
    n = max(k for _, k in raw) + 1
    answers, dropped = [{} for _ in range(n)], {}
    for (s, k), r in raw.items():
        found, rejected = parse_answer(r["text"], 2)
        answers[k][s], d = clean_tuples(found, TEXT[split][s])
        dropped[s, k] = rejected + d
    saved = {(r["id"], r["sample"]): r for r in read_jsonl(RUNS_DIR / RUNS[role] / f"parsed_answers_{split}.jsonl")}
    assert saved.keys() == raw.keys()
    assert all([list(t) for t in answers[k][s]] == saved[s, k]["tuples"] and
               len(dropped[s, k]) == len(saved[s, k]["dropped"]) for s, k in raw), (role, split)
    return answers, dropped


def voted(answers: list[dict], split: str, ignore_case: bool = False) -> dict:
    """Порог — большинство; регистр важен, как у авторов и в finalize. VA уже обрезаны в clean_tuples."""
    return {s: vote([a[s] for a in answers], None, ignore_case=ignore_case) for s in GOLD[split]}


# ---------- Метрики ----------
def summary(preds: dict, split: str) -> dict:
    gold = GOLD[split]
    off = score(to_records(preds, 2), GOLD_REC[split], 2, SCRIPT)
    assert abs(off["cF1"] - fast_cf1(preds, gold)) < 1e-9
    pairs = [m for s in gold for m in matched_pairs(preds[s], gold[s])]
    n_pred, n_gold = sum(map(len, preds.values())), sum(map(len, gold.values()))
    return {"cF1": off["cF1"], "cPrecision": off["cPrecision"], "cRecall": off["cRecall"],
            "pair_F1": 2 * len(pairs) / (n_pred + n_gold),
            "mean_va_quality": float(np.mean([va_quality(p, g) for p, g in pairs])),
            "matched": len(pairs), "predicted": n_pred, "gold": n_gold, "ci": own_ci(preds, split)}


def own_ci(preds, split: str) -> list[float]:
    """Интервал cF1; для списка систем — их средней cF1, усреднение внутри каждой выборки отзывов."""
    vals = []
    for p in [preds] if isinstance(preds, dict) else preds:
        c = review_counts(p, GOLD[split])
        s = review_weights(len(c), N_BOOT, SEED) @ c
        vals.append(2 * s[:, 0] / (s[:, 1] + s[:, 2]))
    return np.quantile(np.mean(vals, axis=0), [0.025, 0.975]).tolist()


def diff(a, b, split: str) -> dict:
    """cF1(b) − cF1(a), парный бутстрэп по отзывам; списки систем усредняются внутри каждой выборки."""
    a, b = ([x] if isinstance(x, dict) else x for x in (a, b))
    stack = lambda ps: np.stack([review_counts(p, GOLD[split]) for p in ps])
    r = bootstrap_diff_counts(stack(a), stack(b), N_BOOT, SEED)
    return {k: r[k] for k in ("cf1_a", "cf1_b", "diff", "ci_low", "ci_high")}


def show(d: dict) -> str:
    return f"{100 * d['diff']:+.2f} [{100 * d['ci_low']:+.2f}; {100 * d['ci_high']:+.2f}]"


def published(model: str, split: str) -> list[dict]:
    """Опубликованные ответы nchellwig: test — 5 сидов инференса (train+dev), dev — один набор Gemma (train)."""
    if split == "test":
        bases = [NCH / f"results/results_test-train_dev/{seed}" / PUB_DIR[model] for seed in range(5)]
    else:
        bases = [NCH / "results/results_dev-train" / PUB_DIR[model]]
    out = []
    for base in bases:
        ans = [records_to_dict(read_jsonl(base / f"2_rus_restaurant_0_temp0.8_no_guidance_run{i}.jsonl"), 2) for i in range(15)]
        assert all(a.keys() == GOLD[split].keys() for a in ans)
        out.append({s: vote([a[s] for a in ans], None, ignore_case=False) for s in GOLD[split]})
    return out


# ---------- 1. Запуск ----------
def training(role: str) -> dict:
    d = RUNS_DIR / RUNS[role]
    meta, cfg = jload(d / "train_meta.json"), jload(d / "config.json")
    h = meta["history"]
    assert [x["step"] for x in h] == list(range(1, STEPS + 1)) and meta["steps"] == STEPS
    loss, norm = np.array([x["loss"] for x in h]), np.array([x["grad_norm"] for x in h])
    lr = [LR * (i / WARMUP if i < WARMUP else (STEPS - i) / (STEPS - WARMUP)) for i in range(STEPS)]
    ident = meta["identity"]
    mismatch = {k: (v, cfg[k]) for k, v in ident.items() if k in cfg and cfg[k] != v}
    logs = {p.name.split("_")[0]: p.read_text(encoding="utf-8") for p in sorted((d / "logs").glob("*.log"))}
    tlog = logs.get("train", "")
    return {
        "config_mismatch_train_vs_generation": mismatch,
        "train_code_sha256": meta["code_version"]["code_sha256"], "train_code_dirty": meta["code_version"]["differs_from_commit"],
        "train_commit": meta["code_version"]["git_commit"],
        "generation_code_sha256": jload(d / "code_version.json")["code_sha256"],
        "lr_max_abs_error": float(max(abs(a - x["lr"]) for a, x in zip(lr, h))),
        "train_loss_by_epoch": [round(float(loss[i:i + PER_EPOCH].mean()), 4) for i in range(0, STEPS, PER_EPOCH)],
        "train_loss_last10": round(float(loss[-10:].mean()), 4),
        "dev_loss_by_epoch": [x["loss"] for x in meta["val_history"]],
        "dev_loss_steps": [x["step"] for x in meta["val_history"]],
        "loss_max_after_step_10": [float(loss[10:].max()), int(loss[10:].argmax()) + 11],
        "grad_norm_max_after_step_10": [float(norm[10:].max()), int(norm[10:].argmax()) + 11],
        "adapter_weights": meta["adapter_weights"], "adapter_check": jload(d / "adapter_check.json")["effect"],
        "adapter_noise": jload(d / "adapter_check.json")["noise"],
        "physical_batch": meta["physical_batch_last"], "gpu": meta["gpu_last"],
        "train_seconds_this_session": meta["seconds_this_session"],
        "seconds_per_step": meta["seconds_this_session"] / STEPS, "peak_memory_gib": meta["peak_memory_gib"],
        "train_log_in_archive": "шаг 390/390" in tlog,
        "resumed": "Продолжаю с шага" in tlog, "oom_in_logs": any("Не хватило видеопамяти" in t or "OutOfMemory" in t for t in logs.values()),
        "checkpoint_upload_minutes": [float(x) for x in re.findall(r"Чекпойнт step-\d+ загружен .* за ([\d.]+) мин", tlog)],
        "dev_loss_eval_seconds": [int(x) for x in re.findall(r"средние потери на dev .* (\d+) с", tlog)],
        "model_memory_before_training_gib": [float(x) for x in re.findall(r"занято ([\d.]+) ГиБ", tlog)],
    }


def generation_log(role: str) -> dict:
    d = RUNS_DIR / RUNS[role]
    text = re.sub(r"\x1b\[[0-9;]*m", "", next((d / "logs").glob("generate_*.log")).read_text(encoding="utf-8"))
    chunks = defaultdict(list)
    for split, done, secs in re.findall(r"(dev|test): (\d+)/\d+ ответов, порция за (\d+) с", text):
        chunks[split].append(int(secs))
    args = re.search(r"non-default args: (\{.*?\}), 'model'", text) or re.search(r"non-default args: (\{.*)", text)
    find = lambda pat: [float(x.replace(",", "")) for x in re.findall(pat, text)]
    return {
        "already_done": {s: int(n) for s, n in re.findall(r"(dev|test): предложений \d+, ответов готово (\d+)", text)},
        "profile": re.findall(r"Запуск vLLM, профиль (\S+)", text),
        "vllm_args": {k: v for k, v in re.findall(r"'(gpu_memory_utilization|max_num_seqs|max_num_batched_tokens|seed|enforce_eager)': ([\w.]+)",
                                                     args[1] if args else "")},
        "chunk_seconds": dict(chunks), "generation_minutes": find(r"Генерация закончена за ([\d.]+) мин"),
        "model_loading_gib": find(r"Model loading took ([\d.]+) GiB"), "kv_cache_gib": find(r"Available KV cache memory: ([\d.]+) GiB"),
        "kv_cache_tokens": find(r"GPU KV cache size: ([\d,]+) tokens"), "max_concurrency": find(r"per request: ([\d.]+)x"),
        "adapter_effect": find(r"разница logprobs с адаптером и без него ([\d.]+)"),
        "errors": len(re.findall(r"Traceback|CUDA out of memory|OutOfMemoryError", text)),
    }


def notebook_summary() -> dict:
    """Итоговые строки ноутбуков: статус, cF1 dev и test, время запуска в этом сеансе."""
    out = {}
    for nb in NOTEBOOKS:
        if not nb.is_file():
            continue
        cells = jload(nb)["cells"]
        text = "".join("".join(o.get("text", "")) for c in cells if c["cell_type"] == "code" for o in c.get("outputs", []))
        for name, status, dev, test, t in re.findall(r"^(\S+_seed\d)\s+(готов[^\d]*?)\s+([\d.]+)\s+([\d.]+)\s+(\d+ ч \d+ мин)", text, re.M):
            out[name] = {"status": status.strip(), "dev": float(dev), "test": float(test), "session_time": t}
    return out


# ---------- 2. Ответы ----------
def answer_stats(raw: dict, answers: list[dict], dropped: dict) -> dict:
    reasons = Counter(d["reason"] for ds in dropped.values() for d in ds)
    kept = sum(len(v) for a in answers for v in a.values())
    empty = [(s, k) for s, k in raw if not answers[k][s]]
    tokens = np.array([r["n_tokens"] for r in raw.values()])
    texts = defaultdict(set)
    for (s, k), r in raw.items():
        texts[s].add(r["text"])
    total = kept + sum(reasons.values())
    return {
        "answers": len(raw), "finish_reasons": dict(Counter(r["finish_reason"] for r in raw.values())),
        "empty_text": sum(not r["text"].strip() for r in raw.values()),
        "literal_empty_list": sum(r["text"].strip() == "[]" for r in raw.values()),
        "unclosed": sum(not r["text"].strip().endswith("]") for r in raw.values()),
        "answers_without_tuples": len(empty), "answers_without_tuples_share": len(empty) / len(raw),
        "empty_because_all_dropped": sum(bool(dropped[k]) for k in empty),
        "answers_with_drop_share": sum(bool(d) for d in dropped.values()) / len(raw),
        "tuples_kept": kept, "tuples_total": total, "dropped": dict(reasons),
        "not_in_text_share": reasons["not_in_text"] / total, "tuples_per_answer": total / len(raw),
        "tokens_mean": float(tokens.mean()), "tokens_p99": float(np.percentile(tokens, 99)), "tokens_max": int(tokens.max()),
        "tokens_total": int(tokens.sum()), "distinct_texts": float(np.mean([len(v) for v in texts.values()])),
    }


def agreement(answers: list[dict], split: str) -> dict:
    """Насколько похожи ответы на одно предложение по набору пар без VA."""
    f1, distinct = [], []
    for s in GOLD[split]:
        keys = [frozenset(t[:2] for t in a[s]) for a in answers]
        distinct.append(len(set(keys)))
        f1 += [2 * len(x & y) / (len(x) + len(y)) if x or y else 1.0 for x, y in combinations(keys, 2)]
    return {"distinct_pair_sets": float(np.mean(distinct)), "pairwise_F1": float(np.mean(f1)),
            "all_same_share": float(np.mean(np.array(distinct) == 1))}


def va_errors(preds: dict, split: str) -> dict:
    """Ошибка VA на совпавших парах, предсказание − gold, по полярности gold. Предсказание округлено как в отправке."""
    groups = defaultdict(list)
    for s, g in GOLD[split].items():
        for p, t in matched_pairs(preds[s], g):
            pv, pa = float("%.2f" % p[-2]), float("%.2f" % p[-1])
            row = (pv - t[-2], pa - t[-1], va_quality(p, t))
            groups["все"].append(row)
            groups["valence ≥ 5" if t[-2] >= 5 else "valence < 5"].append(row)
    out = {}
    for k in ("все", "valence ≥ 5", "valence < 5"):
        a = np.array(groups[k])
        out[k] = {"pairs": len(a), "v_bias": float(a[:, 0].mean()), "v_mae": float(np.abs(a[:, 0]).mean()),
                  "a_bias": float(a[:, 1].mean()), "a_mae": float(np.abs(a[:, 1]).mean()), "va_quality": float(a[:, 2].mean())}
    return out


def random_subsets(answers: list[dict], split: str, k: int = 15) -> dict:
    """cF1 при k ответах из всех N одного обучения: разброс от выбора ответов при том же адаптере."""
    rng = np.random.default_rng(SEED)
    vals = [fast_cf1(voted([answers[i] for i in rng.choice(len(answers), k, replace=False)], split), GOLD[split])
            for _ in range(N_SUBSETS)]
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "min": float(min(vals)), "max": float(max(vals))}


# ---------- Сборка ----------
def main() -> None:
    r = {"training": {}, "generation_log": {}, "answers": {}, "metrics": {}, "agreement": {}, "va_errors": {},
         "subsets15_of_30": {}, "comparisons": {s: {} for s in SPLITS}, "checks": {}}
    preds = {s: {} for s in SPLITS}
    for role, name in RUNS.items():
        r["training"][role] = training(role)
        r["generation_log"][role] = generation_log(role)
        saved = jload(RUNS_DIR / name / "metrics.json")["splits"]
        for split in SPLITS:
            raw = load_raw(role, split)
            answers, dropped = parse_all(role, split, raw)
            n = len(answers)
            r["answers"][f"{role} {split}"] = answer_stats(raw, answers, dropped)
            r["agreement"][f"{role} {split}"] = agreement(answers[:15], split)
            systems = {f"{role}": answers[:15]}
            if n == 30:
                systems |= {f"{role}x30": answers, f"{role}[15-29]": answers[15:]}
                r["subsets15_of_30"][f"{role} {split}"] = random_subsets(answers, split)
            for sys_name, ans in systems.items():
                p = voted(ans, split)
                preds[split][sys_name] = p
                r["metrics"][f"{sys_name} {split}"] = summary(p, split)
                r["metrics"][f"{sys_name} {split}"]["cF1_ignore_case"] = fast_cf1(voted(ans, split, True), GOLD[split])
            r["va_errors"][f"{role} {split}"] = va_errors(preds[split][role], split)
            # Сверка с файлами из архива: предсказания и metrics.json
            for k, suffix in ((15, ""), (30, "_n30")):
                if k <= n:
                    file_rec = read_jsonl(RUNS_DIR / name / f"predictions_{split}{suffix}.jsonl")
                    own = to_records(preds[split][role if k == 15 else f"{role}x30"], 2)
                    r["checks"][f"{role} {split} predictions_n{k}_equal"] = file_rec == own
                    r["checks"][f"{role} {split} metrics_n{k}_abs_diff"] = abs(
                        saved[split]["by_votes"][str(k)]["official"]["cF1"] - r["metrics"][f"{role if k == 15 else role + 'x30'} {split}"]["cF1"])
    r["notebooks"] = notebook_summary()

    # Сверка с экспериментом 04 (без учёта регистра, без сдвига)
    if EXP04_METRICS.is_file():
        e4 = jload(EXP04_METRICS)
        for split in SPLITS:
            for sys_name in ("M0", "M1", "G0", "G1", "M0x30", "M1x30"):
                theirs = e4[split]["systems"][sys_name]["without_shift"]["cF1"]
                r["checks"][f"exp04 {sys_name} {split} abs_diff_ignore_case"] = abs(theirs - r["metrics"][f"{sys_name} {split}"]["cF1_ignore_case"])

    # Опорные системы
    m_prime = records_to_dict(read_jsonl(EXP02_PRED), 2)
    pub = {"M test": published("M", "test"), "G test": published("G", "test"), "G dev": published("G", "dev")}
    r["references"] = {k: [fast_cf1(p, GOLD[k.split()[1]]) for p in v] for k, v in pub.items()}
    r["references"]["M' test (эксперимент 02)"] = fast_cf1(m_prime, GOLD["test"])
    for split in SPLITS:
        r["references"][f"mean M0 M1 {split} ci"] = own_ci([preds[split]["M0"], preds[split]["M1"]], split)
        r["references"][f"mean G0 G1 {split} ci"] = own_ci([preds[split]["G0"], preds[split]["G1"]], split)

    P, C = preds, r["comparisons"]
    for split in SPLITS:
        p = P[split]
        C[split]["M1 − M0"] = diff(p["M0"], p["M1"], split)
        C[split]["G1 − G0"] = diff(p["G0"], p["G1"], split)
        C[split]["M1x30 − M0x30"] = diff(p["M0x30"], p["M1x30"], split)
        for m in ("M0", "M1"):
            C[split][f"{m}[15-29] − {m}"] = diff(p[m], p[f"{m}[15-29]"], split)
            C[split][f"{m}x30 − {m}"] = diff(p[m], p[f"{m}x30"], split)
        C[split]["среднее G0 G1 − среднее M0 M1"] = diff([p["M0"], p["M1"]], [p["G0"], p["G1"]], split)
    t = P["test"]
    for m in ("M0", "M1"):
        C["test"][f"{m} − M' (эксп. 02)"] = diff(m_prime, t[m], "test")
    C["test"]["среднее M0 M1 − M' (эксп. 02)"] = diff(m_prime, [t["M0"], t["M1"]], "test")
    C["test"]["среднее M0 M1 − опубл. M (5 сидов)"] = diff(pub["M test"], [t["M0"], t["M1"]], "test")
    C["test"]["среднее G0 G1 − опубл. G (5 сидов)"] = diff(pub["G test"], [t["G0"], t["G1"]], "test")
    for g in ("G0", "G1"):
        C["dev"][f"{g} − опубл. G dev (train)"] = diff(pub["G dev"], P["dev"][g], "dev")
    C["dev"]["среднее G0 G1 − опубл. G dev (train)"] = diff(pub["G dev"], [P["dev"]["G0"], P["dev"]["G1"]], "dev")
    r["va_errors"]["опубл. G dev"] = va_errors(pub["G dev"][0], "dev")

    (HERE / "analysis.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    report(r)


def report(r: dict) -> None:
    print("== Проверки")
    for k, v in r["checks"].items():
        print(f"  {k}: {v}")
    print("\n== Обучение")
    for role, t in r["training"].items():
        print(f"  {role}: код обучения {t['train_code_sha256'][:12]} (правки: {t['train_code_dirty']}), генерации {t['generation_code_sha256'][:12]};"
              f" расхождения конфигурации {t['config_mismatch_train_vs_generation']}; lr ошибка {t['lr_max_abs_error']:.1e}")
        print(f"      потери train по эпохам {t['train_loss_by_epoch']}, последние 10 шагов {t['train_loss_last10']}")
        print(f"      потери dev по эпохам {t['dev_loss_by_epoch']}")
        print(f"      max loss после 10 шага {t['loss_max_after_step_10']}, max норма {t['grad_norm_max_after_step_10']}")
        print(f"      {t['train_seconds_this_session'] / 60:.1f} мин, {t['seconds_per_step']:.1f} с/шаг, пик {t['peak_memory_gib']} ГиБ, батч {t['physical_batch']},"
              f" лог обучения в архиве: {t['train_log_in_archive']}, продолжение {t['resumed']}, OOM {t['oom_in_logs']}")
        print(f"      адаптер {t['adapter_weights']}, эффект {t['adapter_check']['mean']:.4f}, шум {t['adapter_noise']['max']}")
        print(f"      чекпойнты {t['checkpoint_upload_minutes']}, оценка dev {t['dev_loss_eval_seconds']} с, до обучения {t['model_memory_before_training_gib']} ГиБ")
    print("\n== Генерация (логи этого сеанса)")
    for role, g in r["generation_log"].items():
        print(f"  {role}: {g}")
    for role in RUNS:
        for split in SPLITS:
            a = r["answers"][f"{role} {split}"]
            secs = sum(r["generation_log"][role]["chunk_seconds"].get(split, []))
            rate = f"{a['answers'] / secs:.2f} отв/с, {a['tokens_total'] / secs:.0f} ток/с" if secs else "в этом сеансе не генерировалось"
            print(f"  {role} {split}: {a['answers']} ответов, {secs} с, {rate}")
    print("  ноутбуки:", r["notebooks"])
    print("\n== Ответы")
    for k, a in r["answers"].items():
        print(f"  {k}: finish {a['finish_reasons']}, пустой текст {a['empty_text']}, '[]' {a['literal_empty_list']}, незакрытых {a['unclosed']};"
              f" без кортежей {a['answers_without_tuples']} ({100 * a['answers_without_tuples_share']:.2f}%), из них всё отсеяно {a['empty_because_all_dropped']};"
              f" с отсевом {100 * a['answers_with_drop_share']:.1f}%; отсеяно {a['dropped']} из {a['tuples_total']}"
              f" (не из текста {100 * a['not_in_text_share']:.2f}%); кортежей на ответ {a['tuples_per_answer']:.2f};"
              f" токенов {a['tokens_mean']:.1f} / p99 {a['tokens_p99']:.0f} / max {a['tokens_max']}; разных текстов {a['distinct_texts']:.2f}")
    print("\n== Разнообразие (первые 15 ответов)")
    for k, a in r["agreement"].items():
        print(f"  {k}: наборов пар {a['distinct_pair_sets']:.2f}, попарная F1 {a['pairwise_F1']:.3f}, все одинаковы {100 * a['all_same_share']:.0f}%")
    print("\n== Метрики")
    for k, m in r["metrics"].items():
        print(f"  {k}: cF1 {pct(m['cF1'])} [{pct(m['ci'][0])}; {pct(m['ci'][1])}], cPrec {pct(m['cPrecision'])}, cRec {pct(m['cRecall'])},"
              f" F1 пар {pct(m['pair_F1'])}, VA {pct(m['mean_va_quality'])}, совпало {m['matched']}, предсказано {m['predicted']};"
              f" без учёта регистра {pct(m['cF1_ignore_case'])}")
    for k, v in r["subsets15_of_30"].items():
        print(f"  15 из 30 случайно, {k}: {pct(v['mean'])} ± {pct(v['sd'])} ({pct(v['min'])}–{pct(v['max'])})")
    print("  опорные:", {k: ([pct(x) for x in v] if isinstance(v, list) and not k.endswith("ci") else
                             [pct(x) for x in v] if isinstance(v, list) else pct(v)) for k, v in r["references"].items()})
    print("\n== Сравнения")
    for split, cs in r["comparisons"].items():
        for k, d in cs.items():
            print(f"  {split} {k}: {pct(d['cf1_b'])} против {pct(d['cf1_a'])}, {show(d)}")
    print("\n== Ошибка VA на совпавших парах")
    for k, groups in r["va_errors"].items():
        for g, v in groups.items():
            print(f"  {k} {g}: пар {v['pairs']}, valence {v['v_bias']:+.2f} / {v['v_mae']:.2f}, arousal {v['a_bias']:+.2f} / {v['a_mae']:.2f}, VA {pct(v['va_quality'])}")


if __name__ == "__main__":
    main()
