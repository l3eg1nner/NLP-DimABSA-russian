"""Diagnostics on the published answers of other corpora and thresholds. No GPU needed. Writes diagnostics.json.

thresholds  one Mistral with thresholds 8-12 of 15 and the 15M+15G mix with threshold 16 of 30, Russian test, mean of inference seeds 0-2
corpora     the 15M+15G mix against 15 Mistral answers on the eight corpora of the task, inference seed 0
shift       transfer of the arousal constant of Gemma from dev to test on the same corpora, inference seed 0
All scores are computed on test and are not used to select parameters.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dimabsa.bootstrap import paired_bootstrap  # noqa: E402
from dimabsa.data import load_gold, read_jsonl, records_to_dict  # noqa: E402
from dimabsa.evaluate import clip_va, fast_cf1, matched_pairs  # noqa: E402
from dimabsa.shift import apply_arousal_shift, estimate_arousal_shift  # noqa: E402
from dimabsa.voting import vote  # noqa: E402

CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
OFFICIAL, NCH = ROOT / CFG["official_repo"], ROOT / CFG["nchellwig_repo"]
CORPORA = [("rus", "restaurant"), ("ukr", "restaurant"), ("tat", "restaurant"), ("eng", "restaurant"),
           ("eng", "laptop"), ("jpn", "hotel"), ("zho", "restaurant"), ("zho", "laptop")]
BOOT = {"n_boot": CFG["n_boot"], "seed": CFG["bootstrap_seed"]}


def gold_of(t: int, lang: str, domain: str, split: str) -> dict:
    return records_to_dict(load_gold(OFFICIAL / "task-dataset/track_a", t, lang, domain, split), t)


def answers(model: str, t: int, lang: str, domain: str, split: str, seed: int = 0) -> list[dict]:
    base = NCH / "results" / ("results_dev-train" if split == "dev" else f"results_test-train_dev/{seed}") / CFG["models"][model]
    return [records_to_dict(read_jsonl(base / f"{t}_{lang}_{domain}_{CFG['answer_suffix']}_run{i}.jsonl"), t) for i in range(CFG["n_answers"])]


def voted(pool: list[dict], threshold: int) -> dict:
    return clip_va({s: vote([a[s] for a in pool], threshold, ignore_case=False) for s in pool[0]})


def thresholds(t: int) -> dict:
    gold, seeds = gold_of(t, "rus", "restaurant", "test"), [0, 1, 2]
    pools = [[answers(m, t, "rus", "restaurant", "test", s) for m in ("mistral", "gemma")] for s in seeds]
    mean = lambda preds: 100 * float(np.mean([fast_cf1(p, gold) for p in preds]))  # noqa: E731
    return {"seeds": seeds, "mistral": {str(h): mean([voted(m, h) for m, _ in pools]) for h in range(8, 13)},
            "mix_15M+15G_16": mean([voted(m + g, 16) for m, g in pools])}


def corpus_mix(t: int, lang: str, domain: str) -> dict:
    gold = gold_of(t, lang, domain, "test")
    m, g = (answers(x, t, lang, domain, "test") for x in ("mistral", "gemma"))
    d = paired_bootstrap(voted(m, 8), voted(m + g, 16), gold, **BOOT)
    return {"corpus": f"{lang}-{domain}", "reviews": d["n_reviews"], "mistral": 100 * d["cf1_a"], "gemma": 100 * fast_cf1(voted(g, 8), gold),
            "mix": 100 * d["cf1_b"], **{k: 100 * d[k] for k in ("diff", "ci_low", "ci_high")}}


def corpus_shift(t: int, lang: str, domain: str) -> dict:
    dev, gold = gold_of(t, lang, domain, "dev"), gold_of(t, lang, domain, "test")
    e = estimate_arousal_shift(voted(answers("gemma", t, lang, domain, "dev"), 8), dev, t, **BOOT)
    p = voted(answers("gemma", t, lang, domain, "test"), 8)
    error = np.mean([x[-1] - y[-1] for s, g in gold.items() for x, y in matched_pairs(p[s], g)])
    return {"subtask": t, "corpus": f"{lang}-{domain}", "pairs_dev": e["n_pairs"], "b": e["b"], "se": e["se"], "arousal_error_test": float(error),
            "before": 100 * fast_cf1(p, gold), "after": 100 * fast_cf1(apply_arousal_shift(p, e["b"]), gold)}


def main() -> None:
    out = {"thresholds": {str(t): thresholds(t) for t in (2, 3)},
           "corpora": {str(t): [corpus_mix(t, *c) for c in CORPORA] for t in (2, 3)},
           "shift": [corpus_shift(t, *c) for t in (2, 3) for c in CORPORA]}
    (HERE / "diagnostics.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
