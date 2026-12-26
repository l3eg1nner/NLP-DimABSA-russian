"""Analysis of the run of experiment 02. No GPU needed.

Reads run/ and the published answers, writes run/analysis.json and prints the tables.
Everything except the main score is a diagnostic on test, not used for selection.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT, RUN = HERE.parents[1], HERE / "run"
sys.path.insert(0, str(ROOT / "src"))

from dimabsa.bootstrap import bootstrap_diff_counts, review_counts, review_weights  # noqa: E402
from dimabsa.data import load_gold, read_jsonl, records_to_dict  # noqa: E402
from dimabsa.evaluate import clip_va, fast_cf1, matched_pairs, score, to_records, va_quality  # noqa: E402
from dimabsa.voting import vote  # noqa: E402

N, N_SUBSETS, N_BOOT, SEED = 15, 200, 10000, 2026
OFFICIAL, NCH = ROOT.parent / "external/DimABSA2026", ROOT.parent / "external/nchellwig-dimabsa"
SCRIPT = OFFICIAL / "evaluation_script/metrics_subtask_1_2_3.py"
MODELS = {"M": "unsloth_Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit", "G": "unsloth_gemma-3-27b-it-bnb-4bit"}
GOLD_REC = load_gold(OFFICIAL / "task-dataset/track_a", 2, "rus", "restaurant", "test")
GOLD, TEXT = records_to_dict(GOLD_REC, 2), {r["ID"]: r["Text"] for r in GOLD_REC}
pct = lambda x, d=2: f"{100 * x:.{d}f}"


# ---------- Loading and voting ----------
def published(model: str, seed: int) -> list[dict]:
    base = NCH / f"results/results_test-train_dev/{seed}" / MODELS[model]
    out = [records_to_dict(read_jsonl(base / f"2_rus_restaurant_0_temp0.8_no_guidance_run{i}.jsonl"), 2) for i in range(N)]
    assert all(a.keys() == GOLD.keys() for a in out)
    return out


def load_parsed() -> tuple[list[dict], dict]:
    """Answers by number and the tuples removed from each answer (inexact quotes, repeats)."""
    answers, dropped = [{} for _ in range(N)], {}
    for r in read_jsonl(RUN / "parsed_answers_test.jsonl"):
        answers[r["sample"]][r["id"]] = [tuple(t) for t in r["tuples"]]
        dropped[r["id"], r["sample"]] = r["dropped"]
    assert dropped.keys() == {(s, k) for s in GOLD for k in range(N)}
    return answers, dropped


def voted(answers: list[dict], threshold=None) -> dict:
    """The default threshold is a majority, case-sensitive, as in the authors' code and in experiment 01."""
    return clip_va({s: vote([a[s] for a in answers], threshold, ignore_case=False) for s in GOLD})


# ---------- Metrics ----------
def summary(preds: dict) -> dict:
    off = score(to_records(preds, 2), GOLD_REC, 2, SCRIPT)
    assert abs(off["cF1"] - fast_cf1(preds, GOLD)) < 1e-9
    pairs = [m for s in GOLD for m in matched_pairs(preds[s], GOLD[s])]
    n_pred, n_gold = sum(map(len, preds.values())), sum(map(len, GOLD.values()))
    return {**off, "pair_precision": len(pairs) / n_pred, "pair_recall": len(pairs) / n_gold,
            "pair_F1": 2 * len(pairs) / (n_pred + n_gold), "mean_va_quality": float(np.mean([va_quality(p, g) for p, g in pairs])),
            "matched": len(pairs), "predicted": n_pred, "gold": n_gold}


def own_ci(preds) -> list[float]:
    """Interval of cF1 itself; for a list of predictions, of their mean cF1, averaged within each resample of reviews."""
    vals = []
    for p in [preds] if isinstance(preds, dict) else preds:
        c = review_counts(p, GOLD)
        s = review_weights(len(c), N_BOOT, SEED) @ c
        vals.append(2 * s[:, 0] / (s[:, 1] + s[:, 2]))
    return np.quantile(np.mean(vals, axis=0), [0.025, 0.975]).tolist()


def diff(a, b) -> dict:
    """cF1(b) − cF1(a); lists of predictions are averaged over the variants within each resample of reviews."""
    a, b = ([x] if isinstance(x, dict) else x for x in (a, b))
    r = bootstrap_diff_counts(np.stack([review_counts(p, GOLD) for p in a]), np.stack([review_counts(p, GOLD) for p in b]), N_BOOT, SEED)
    return {k: r[k] for k in ("diff", "ci_low", "ci_high")}


def show(d: dict) -> str:
    return f"{100 * d['diff']:+.2f} [{100 * d['ci_low']:+.2f}; {100 * d['ci_high']:+.2f}]"


# ---------- 1. Run ----------
def run_check() -> dict:
    meta = json.loads((RUN / "train_meta.json").read_text(encoding="utf-8"))
    h = meta["history"]
    loss = np.array([x["loss"] for x in h])
    assert [x["step"] for x in h] == list(range(1, 406))
    return {"steps": len(h), "loss_by_epoch": [round(float(loss[i:i + 81].mean()), 4) for i in range(0, 405, 81)],
            "train_minutes": meta["seconds_this_session"] / 60, "seconds_per_step": meta["seconds_this_session"] / 405,
            "peak_memory_gib": meta["peak_memory_gib"]}


# ---------- 2. Answers ----------
def agreement(answers: list[dict]) -> dict:
    """How similar the answers to one sentence are in terms of the set of pairs (without VA)."""
    f1, distinct = [], []
    for s in GOLD:
        keys = [frozenset(t[:2] for t in a[s]) for a in answers]
        distinct.append(len(set(keys)))
        f1 += [2 * len(x & y) / (len(x) + len(y)) if x or y else 1.0 for x, y in combinations(keys, 2)]
    return {"distinct_pair_sets": float(np.mean(distinct)), "pairwise_F1": float(np.mean(f1)),
            "all_same_share": float(np.mean(np.array(distinct) == 1))}


def answer_stats(answers: list[dict], dropped: dict) -> dict:
    reasons = Counter(d["reason"] for ds in dropped.values() for d in ds)
    kept = sum(len(v) for a in answers for v in a.values())
    return {"answers": len(dropped), "answers_without_tuples": sum(not v for a in answers for v in a.values()),
            "answers_with_drop": sum(bool(d) for d in dropped.values()), "tuples_kept": kept, "dropped": dict(reasons),
            "not_in_text_share": reasons["not_in_text"] / (kept + sum(reasons.values()))}


def subsets(answers: list[dict]) -> dict:
    """cF1 with k answers, threshold is a majority. k=1 is the mean over 15 answers, 5 and 10 use random subsets."""
    rng, out = np.random.default_rng(SEED), {}
    for k in (1, 5, 10, 15):
        picks = [[i] for i in range(N)] if k == 1 else [range(N)] if k == N else [rng.choice(N, k, replace=False) for _ in range(N_SUBSETS)]
        vals = [fast_cf1(voted([answers[i] for i in p]), GOLD) for p in picks]
        out[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                  "min": float(min(vals)), "max": float(max(vals))}
    return out


# ---------- 3. Quote repair ----------
EDGE = " \t\n.,;:!?…«»\"'()[]-–—"


def repair_quote(q: str, text: str) -> tuple[str | None, str]:
    """Order: exact, case-insensitive, trimmed edges, closest fragment of whole words (from 0.85)."""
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
    near_gold = defaultdict(set)  # upper bound: numbers of answers where a removed tuple resembles a pair from gold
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


# ---------- 4. Errors ----------
def related(x: str, y: str) -> bool:
    """The fragments overlap: one string is inside the other or they share a word (the data have no positions)."""
    x, y = x.lower(), y.lower()
    return x in y or y in x or bool(set(re.findall(r"\w{3,}", x)) & set(re.findall(r"\w{3,}", y)))


KINDS = ("opinion boundary", "aspect boundary", "both boundaries", "same aspect, other opinion", "same opinion, other aspect")


def kind(p, g) -> str | None:
    (pa, po), (ga, go) = [x.lower() for x in p[:2]], [x.lower() for x in g[:2]]
    a, o = (2 if pa == ga else 1 if related(pa, ga) else 0), (2 if po == go else 1 if related(po, go) else 0)
    return {(2, 1): KINDS[0], (1, 2): KINDS[1], (1, 1): KINDS[2], (2, 0): KINDS[3], (0, 2): KINDS[4]}.get((a, o))


def errors(preds: dict) -> dict:
    """Unmatched predictions and gold tuples are aligned one to one, the closest kinds of errors first."""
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
    fix["missed pairs"] = 2 * (tp + left_g * q) / (n + left_g) - base
    fix["extra pairs"] = 2 * tp / (n - left_p) - base
    fix["VA of matched pairs"] = 2 * len(matched_q) / n - base
    return {"count": {**{k: count[k] for k in KINDS}, "missed pairs": left_g, "extra pairs": left_p, "VA of matched pairs": len(matched_q)},
            "cF1_gain_if_fixed": fix}


def va_errors(preds_list: list[dict]) -> dict:
    """Error = prediction − gold on matched pairs; several inference seeds are pooled."""
    out = {}
    for name, cond in (("all", lambda g: True), ("valence ≥ 5", lambda g: g[-2] >= 5), ("valence < 5", lambda g: g[-2] < 5)):
        e = np.array([(p[-2] - g[-2], p[-1] - g[-1], va_quality(p, g)) for preds in preds_list for s in GOLD
                      for p, g in matched_pairs(preds[s], GOLD[s]) if cond(g)])
        out[name] = {"pairs": len(e) / len(preds_list), "V_bias": float(e[:, 0].mean()), "V_mae": float(abs(e[:, 0]).mean()),
                     "A_bias": float(e[:, 1].mean()), "A_mae": float(abs(e[:, 1]).mean()), "quality": float(e[:, 2].mean())}
    return out


def main() -> None:
    res = {"run": run_check()}
    ours, dropped = load_parsed()
    pm, pg = [published("M", s) for s in range(5)], published("G", 0)
    p_ours, p_pub, p_gem = voted(ours), [voted(a) for a in pm], voted(pg)

    saved = read_jsonl(RUN / "predictions_test.jsonl")
    assert to_records(p_ours, 2) == saved, "the stored predictions were not reproduced"
    official = json.loads((RUN / "metrics.json").read_text(encoding="utf-8"))["splits"]["test"]["official"]
    recomputed = score(saved, GOLD_REC, 2, SCRIPT)
    assert all(abs(official[k] - recomputed[k]) < 1e-12 for k in official), "metrics.json was not reproduced"

    pub = [summary(p) for p in p_pub]
    res["metric"] = {"ours": summary(p_ours), "ours_ci": own_ci(p_ours), "published_mean_ci": own_ci(p_pub), "published_per_seed": pub,
                     "ours_ignore_case_cF1": fast_cf1(clip_va({s: vote([a[s] for a in ours]) for s in GOLD}), GOLD),
                     "published_mean": {k: float(np.mean([x[k] for x in pub])) for k in pub[0]},
                     "ours_minus_published": diff(p_pub, p_ours),
                     "ours_minus_published_per_seed": [diff(p, p_ours) for p in p_pub]}
    res["answers"] = {"ours": answer_stats(ours, dropped), "agreement_ours": agreement(ours), "agreement_published_seed0": agreement(pm[0]),
                      "subsets_ours": subsets(ours), "subsets_published_seed0": subsets(pm[0])}
    res["repair"] = repair(ours, dropped)
    res["errors"] = {"ours": errors(p_ours), "published_seed0": errors(p_pub[0])}
    res["va"] = {"ours": va_errors([p_ours]), "published": va_errors(p_pub)}
    mixes = {"our 15M + published 15G": voted(ours + pg, 16), "published 15M + published 15G": voted(pm[0] + pg, 16),
             "our 15M + published 15M": voted(ours + pm[0], 16)}
    res["mixes"] = {k: {**summary(p), "ci": own_ci(p), "minus_ours": diff(p_ours, p), "minus_published_M_seed0": diff(p_pub[0], p),
                        "minus_published_G_seed0": diff(p_gem, p)} for k, p in mixes.items()}
    a, b, c = mixes.values()
    res["mix_diffs"] = {"our M+G − published M+G": diff(b, a), "our M+G − (our M + published M)": diff(c, a), "published M+G − (our M + published M)": diff(c, b)}
    # How far two trainings of Mistral agree with each other and with Gemma: F1 of pairs after voting
    def overlap(x, y):
        i = sum(len({tuple(q.lower() for q in t[:2]) for t in x[s]} & {tuple(q.lower() for q in t[:2]) for t in y[s]}) for s in GOLD)
        return 2 * i / (sum(map(len, x.values())) + sum(map(len, y.values())))
    res["overlap_F1"] = {"our M / published M, seed 0": overlap(p_ours, p_pub[0]), "published M, seed 0 / seed 1": overlap(p_pub[0], p_pub[1]),
                         "our M / published G": overlap(p_ours, p_gem), "published M / published G": overlap(p_pub[0], p_gem)}
    (RUN / "analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    report(res)


def report(r: dict) -> None:
    print("RUN", json.dumps(r["run"], ensure_ascii=False))
    m = r["metric"]
    keys = ("cF1", "cPrecision", "cRecall", "pair_F1", "pair_precision", "pair_recall", "mean_va_quality")
    print("\n| | " + " | ".join(keys) + " | matched | predicted |\n" + "|---" * 10 + "|")
    for name, x in [("ours", m["ours"]), ("published, mean", m["published_mean"])] + [(f"published, seed {i}", x) for i, x in enumerate(m["published_per_seed"])]:
        print(f"| {name} | " + " | ".join(pct(x[k]) for k in keys) + f" | {x['matched']:.1f} | {x['predicted']:.1f} |")
    print("CI of ours", [pct(x) for x in m["ours_ci"]], "| ours − published mean", show(m["ours_minus_published"]),
          "| by seed", "; ".join(map(show, m["ours_minus_published_per_seed"])))
    print("ours, case-insensitive voting:", pct(m["ours_ignore_case_cF1"]))
    a = r["answers"]
    print("\nANSWERS", json.dumps(a["ours"], ensure_ascii=False))
    print("agreement of ours", a["agreement_ours"], "\nagreement of published", a["agreement_published_seed0"])
    for n in ("subsets_ours", "subsets_published_seed0"):
        print(n, {k: f"{pct(v['mean'])} ± {pct(v['sd'])} ({pct(v['min'])}–{pct(v['max'])})" for k, v in a[n].items()})
    print("\nQUOTE REPAIR", json.dumps(r["repair"], ensure_ascii=False), show(r["repair"]["diff"]))
    print("\nERRORS: kind | ours, count | gain | published, count | gain")
    o, p = r["errors"]["ours"], r["errors"]["published_seed0"]
    for k in o["count"]:
        print(f"| {k} | {o['count'][k]} | +{pct(o['cF1_gain_if_fixed'][k])} | {p['count'][k]} | +{pct(p['cF1_gain_if_fixed'][k])} |")
    print("\nVA")
    for who, d in r["va"].items():
        for k, v in d.items():
            print(f"| {who} | {k} | {v['pairs']:.1f} | {v['V_bias']:+.3f} | {v['V_mae']:.3f} | {v['A_bias']:+.3f} | {v['A_mae']:.3f} | {pct(v['quality'])} |")
    print("\nMIXES")
    for k, v in r["mixes"].items():
        print(f"| {k} | {pct(v['cF1'])} [{pct(v['ci'][0])}; {pct(v['ci'][1])}] | {pct(v['cPrecision'])} | {pct(v['cRecall'])} | {v['predicted']} | "
              f"vs ours {show(v['minus_ours'])} | vs published M {show(v['minus_published_M_seed0'])} | vs published G {show(v['minus_published_G_seed0'])}")
    print({k: show(v) for k, v in r["mix_diffs"].items()}, "\n", {k: pct(v) for k, v in r["overlap_F1"].items()})


if __name__ == "__main__":
    main()
