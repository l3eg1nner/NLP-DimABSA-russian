"""Разбор сырых ответов, голосование и официальная оценка. GPU не нужен."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from dimabsa.data import write_jsonl
from dimabsa.evaluate import score, to_records
from dimabsa.voting import vote

from . import answers as ans
from .config import PUBLISHED_CF1, RunConfig
from .data import eval_records
from .parsing import clean_tuples, parse_answer


def evaluate_split(cfg: RunConfig, split: str, out_dir: Path) -> dict:
    gold = eval_records(cfg, split)
    rows = ans.read_answers(cfg.run_dir / cfg.answers_name / split)
    missing = ans.pending([r["ID"] for r in gold], cfg.n_samples, rows)
    if missing:
        raise RuntimeError(f"{split}: не хватает {len(missing)} ответов, запустите генерацию ещё раз")
    reasons, finish, parsed_rows, raw_rows, preds = Counter(), Counter(), [], [], {}
    empty = distinct = same_seed = 0
    allow_null = cfg.lang == "jpn" and cfg.domain == "hotel"  # исключение авторов
    for r in gold:
        samples, texts, seeds = [], set(), set()
        for k in range(cfg.n_samples):
            row = rows[r["ID"], k]
            raw_rows.append(row)
            found, rejected = parse_answer(row["text"], cfg.subtask)
            kept, dropped = clean_tuples(found, r["Text"], allow_null)
            dropped = rejected + dropped
            samples.append(kept)  # пустой и неразобранный ответ тоже передаём как []: порог всегда 8 из 15
            texts.add(row["text"])
            seeds.add(row["seed"])
            finish[row["finish_reason"]] += 1
            reasons.update(d["reason"] for d in dropped)
            empty += not kept
            parsed_rows.append({"id": r["ID"], "sample": k, "tuples": kept, "dropped": dropped})
        distinct += len(texts)
        same_seed += len(seeds) != cfg.n_samples
        assert len(samples) == cfg.n_samples
        preds[r["ID"]] = vote(samples, ignore_case=False)  # авторы сравнивают строки с учётом регистра
    if same_seed:
        raise RuntimeError("У ответов на одно предложение совпали сиды")
    records = to_records(preds, cfg.subtask)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / f"raw_answers_{split}.jsonl", raw_rows)
    write_jsonl(out_dir / f"parsed_answers_{split}.jsonl", parsed_rows)
    write_jsonl(out_dir / f"predictions_{split}.jsonl", records)
    n = len(gold)
    return {"official": score(records, gold, cfg.subtask, cfg.eval_script), "sentences": n,
            "answers": n * cfg.n_samples, "finish_reasons": dict(finish), "dropped_tuples": dict(reasons),
            "answers_without_tuples": empty, "mean_distinct_texts_per_sentence": round(distinct / n, 2),
            "predicted_tuples": sum(map(len, preds.values()))}


def main(argv) -> None:
    cfg = RunConfig.load(argv[0])
    out_dir = cfg.run_dir / f"results_genseed{cfg.gen_seed}"
    published = PUBLISHED_CF1.get((cfg.model_key, cfg.lang, cfg.domain, cfg.subtask))
    metrics = {"run": cfg.run_name, "gen_seed": cfg.gen_seed, "n_samples": cfg.n_samples,
               "published_test_cf1": published, "splits": {s: evaluate_split(cfg, s, out_dir) for s in cfg.eval_splits}}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    cfg.save(out_dir / "config.json")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
