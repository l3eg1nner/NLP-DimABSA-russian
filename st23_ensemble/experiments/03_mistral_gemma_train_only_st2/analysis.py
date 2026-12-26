"""Analysis of experiment 03. No GPU needed.

Reads runs/<run>/, writes analysis.json and prints the tables. The main score is cF1 of each model with 15 answers,
threshold 8, case-sensitive. The rest are diagnostics, not used for selection.
"""
from __future__ import annotations

import json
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

N_BOOT, SEED, N_SUBSETS = 10000, 2026, 100
SPLITS = ("dev", "test")
OFFICIAL, NCH = ROOT.parent / "external/DimABSA2026", ROOT.parent / "external/nchellwig-dimabsa"
SCRIPT = OFFICIAL / "evaluation_script/metrics_subtask_1_2_3.py"
EXP02_PRED = ROOT / "experiments/02_reproduce_mistral_st2/run/predictions_test.jsonl"
EXP04_METRICS = ROOT / "experiments/04_mistral_gemma_ensemble_st2/metrics.json"
RUNS = {
    "M0": "mistral-small-3.2-24b_rus-restaurant_st2_train_only_seed0",
    "M1": "mistral-small-3.2-24b_rus-restaurant_st2_train_only_seed1",
    "G0": "gemma-3-27b_rus-restaurant_st2_train_only_seed0",
    "G1": "gemma-3-27b_rus-restaurant_st2_train_only_seed1",
}
STEPS, PER_EPOCH = 390, 78
PUB_DIR = {"M": "unsloth_Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit", "G": "unsloth_gemma-3-27b-it-bnb-4bit"}

GOLD_REC = {s: load_gold(OFFICIAL / "task-dataset/track_a", 2, "rus", "restaurant", s) for s in SPLITS}
GOLD = {s: records_to_dict(r, 2) for s, r in GOLD_REC.items()}
pct = lambda x: round(100 * float(x), 2)


def jload(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- Loading and voting ----------
def load_parsed(role: str, split: str) -> tuple[list[dict], dict]:
    """Answers by number and the tuples removed from each answer (inexact quotes, repeats)."""
    folder = RUNS_DIR / RUNS[role]
    n = jload(folder / "config.json")["n_samples"]
    answers, dropped = [{} for _ in range(n)], {}
    for r in read_jsonl(folder / f"parsed_answers_{split}.jsonl"):
        answers[r["sample"]][r["id"]] = [tuple(t) for t in r["tuples"]]
        dropped[r["id"], r["sample"]] = r["dropped"]
    assert dropped.keys() == {(s, k) for s in GOLD[split] for k in range(n)}, (role, split)
    return answers, dropped


def voted(answers: list[dict], split: str, ignore_case: bool = False) -> dict:
    """The threshold is a majority; case-sensitive, as in the authors' code and in finalize. VA are already clipped in clean_tuples."""
    return {s: vote([a[s] for a in answers], None, ignore_case=ignore_case) for s in GOLD[split]}


# ---------- Metrics ----------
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
    """Interval of cF1; for a list of systems, of their mean cF1, averaged within each resample of reviews."""
    vals = []
    for p in [preds] if isinstance(preds, dict) else preds:
        c = review_counts(p, GOLD[split])
        s = review_weights(len(c), N_BOOT, SEED) @ c
        vals.append(2 * s[:, 0] / (s[:, 1] + s[:, 2]))
    return np.quantile(np.mean(vals, axis=0), [0.025, 0.975]).tolist()


def diff(a, b, split: str) -> dict:
    """cF1(b) − cF1(a), paired bootstrap over reviews; lists of systems are averaged within each resample."""
    a, b = ([x] if isinstance(x, dict) else x for x in (a, b))
    stack = lambda ps: np.stack([review_counts(p, GOLD[split]) for p in ps])
    r = bootstrap_diff_counts(stack(a), stack(b), N_BOOT, SEED)
    return {k: r[k] for k in ("cf1_a", "cf1_b", "diff", "ci_low", "ci_high")}


def show(d: dict) -> str:
    return f"{100 * d['diff']:+.2f} [{100 * d['ci_low']:+.2f}; {100 * d['ci_high']:+.2f}]"


def published(model: str, split: str) -> list[dict]:
    """Published answers of nchellwig: test has 5 inference seeds (train+dev), dev has one set of Gemma (train)."""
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


# ---------- 1. Training ----------
def training(role: str) -> dict:
    meta = jload(RUNS_DIR / RUNS[role] / "train_meta.json")
    h = meta["history"]
    assert [x["step"] for x in h] == list(range(1, STEPS + 1)) and meta["steps"] == STEPS
    loss = np.array([x["loss"] for x in h])
    return {"train_loss_by_epoch": [round(float(loss[i:i + PER_EPOCH].mean()), 4) for i in range(0, STEPS, PER_EPOCH)],
            "dev_loss_by_epoch": [x["loss"] for x in meta["val_history"]],
            "physical_batch": meta["physical_batch_last"], "gpu": meta["gpu_last"],
            "train_seconds_this_session": meta["seconds_this_session"],
            "seconds_per_step": meta["seconds_this_session"] / STEPS, "peak_memory_gib": meta["peak_memory_gib"]}


# ---------- 2. Answers ----------
def answer_stats(answers: list[dict], dropped: dict) -> dict:
    reasons = Counter(d["reason"] for ds in dropped.values() for d in ds)
    kept = sum(len(v) for a in answers for v in a.values())
    empty = sum(not v for a in answers for v in a.values())
    total = kept + sum(reasons.values())
    return {"answers": len(dropped), "answers_without_tuples": empty, "answers_without_tuples_share": empty / len(dropped),
            "answers_with_drop_share": sum(bool(d) for d in dropped.values()) / len(dropped),
            "tuples_kept": kept, "tuples_total": total, "dropped": dict(reasons),
            "not_in_text_share": reasons["not_in_text"] / total, "tuples_per_answer": total / len(dropped)}


def agreement(answers: list[dict], split: str) -> dict:
    """How similar the answers to one sentence are in terms of the set of pairs without VA."""
    f1, distinct = [], []
    for s in GOLD[split]:
        keys = [frozenset(t[:2] for t in a[s]) for a in answers]
        distinct.append(len(set(keys)))
        f1 += [2 * len(x & y) / (len(x) + len(y)) if x or y else 1.0 for x, y in combinations(keys, 2)]
    return {"distinct_pair_sets": float(np.mean(distinct)), "pairwise_F1": float(np.mean(f1)),
            "all_same_share": float(np.mean(np.array(distinct) == 1))}


def va_errors(preds: dict, split: str) -> dict:
    """VA error on matched pairs, prediction − gold, by gold polarity. Predictions are rounded as in a submission."""
    groups = defaultdict(list)
    for s, g in GOLD[split].items():
        for p, t in matched_pairs(preds[s], g):
            pv, pa = float("%.2f" % p[-2]), float("%.2f" % p[-1])
            row = (pv - t[-2], pa - t[-1], va_quality(p, t))
            groups["all"].append(row)
            groups["valence ≥ 5" if t[-2] >= 5 else "valence < 5"].append(row)
    out = {}
    for k in ("all", "valence ≥ 5", "valence < 5"):
        a = np.array(groups[k])
        out[k] = {"pairs": len(a), "v_bias": float(a[:, 0].mean()), "v_mae": float(np.abs(a[:, 0]).mean()),
                  "a_bias": float(a[:, 1].mean()), "a_mae": float(np.abs(a[:, 1]).mean()), "va_quality": float(a[:, 2].mean())}
    return out


def random_subsets(answers: list[dict], split: str, k: int = 15) -> dict:
    """cF1 with k of all N answers of one training: the spread caused by the choice of answers with the same adapter."""
    rng = np.random.default_rng(SEED)
    vals = [fast_cf1(voted([answers[i] for i in rng.choice(len(answers), k, replace=False)], split), GOLD[split])
            for _ in range(N_SUBSETS)]
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "min": float(min(vals)), "max": float(max(vals))}


# ---------- Assembly ----------
def main() -> None:
    r = {"training": {}, "answers": {}, "metrics": {}, "agreement": {}, "va_errors": {},
         "subsets15_of_30": {}, "comparisons": {s: {} for s in SPLITS}, "checks": {}}
    preds = {s: {} for s in SPLITS}
    for role, name in RUNS.items():
        r["training"][role] = training(role)
        saved = jload(RUNS_DIR / name / "metrics.json")["splits"]
        for split in SPLITS:
            answers, dropped = load_parsed(role, split)
            n = len(answers)
            r["answers"][f"{role} {split}"] = answer_stats(answers, dropped)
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
            # Check against the stored files: predictions and metrics.json
            for k, suffix in ((15, ""), (30, "_n30")):
                if k <= n:
                    file_rec = read_jsonl(RUNS_DIR / name / f"predictions_{split}{suffix}.jsonl")
                    own = to_records(preds[split][role if k == 15 else f"{role}x30"], 2)
                    r["checks"][f"{role} {split} predictions_n{k}_equal"] = file_rec == own
                    r["checks"][f"{role} {split} metrics_n{k}_abs_diff"] = abs(
                        saved[split]["by_votes"][str(k)]["official"]["cF1"] - r["metrics"][f"{role if k == 15 else role + 'x30'} {split}"]["cF1"])

    # Check against experiment 04 (case-insensitive, without shift)
    if EXP04_METRICS.is_file():
        e4 = jload(EXP04_METRICS)
        for split in SPLITS:
            for sys_name in ("M0", "M1", "G0", "G1", "M0x30", "M1x30"):
                theirs = e4[split]["systems"][sys_name]["without_shift"]["cF1"]
                r["checks"][f"exp04 {sys_name} {split} abs_diff_ignore_case"] = abs(theirs - r["metrics"][f"{sys_name} {split}"]["cF1_ignore_case"])

    # Reference systems
    m_prime = records_to_dict(read_jsonl(EXP02_PRED), 2)
    pub = {"M test": published("M", "test"), "G test": published("G", "test"), "G dev": published("G", "dev")}
    r["references"] = {k: [fast_cf1(p, GOLD[k.split()[1]]) for p in v] for k, v in pub.items()}
    r["references"]["M' test (experiment 02)"] = fast_cf1(m_prime, GOLD["test"])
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
        C[split]["mean G0 G1 − mean M0 M1"] = diff([p["M0"], p["M1"]], [p["G0"], p["G1"]], split)
    t = P["test"]
    for m in ("M0", "M1"):
        C["test"][f"{m} − M' (exp. 02)"] = diff(m_prime, t[m], "test")
    C["test"]["mean M0 M1 − M' (exp. 02)"] = diff(m_prime, [t["M0"], t["M1"]], "test")
    C["test"]["mean M0 M1 − published M (5 seeds)"] = diff(pub["M test"], [t["M0"], t["M1"]], "test")
    C["test"]["mean G0 G1 − published G (5 seeds)"] = diff(pub["G test"], [t["G0"], t["G1"]], "test")
    for g in ("G0", "G1"):
        C["dev"][f"{g} − published G dev (train)"] = diff(pub["G dev"], P["dev"][g], "dev")
    C["dev"]["mean G0 G1 − published G dev (train)"] = diff(pub["G dev"], [P["dev"]["G0"], P["dev"]["G1"]], "dev")
    r["va_errors"]["published G dev"] = va_errors(pub["G dev"][0], "dev")

    (HERE / "analysis.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    report(r)


def report(r: dict) -> None:
    print("== Checks")
    for k, v in r["checks"].items():
        print(f"  {k}: {v}")
    print("\n== Training")
    for role, t in r["training"].items():
        print(f"  {role}: train loss by epoch {t['train_loss_by_epoch']}, dev loss by epoch {t['dev_loss_by_epoch']}")
        print(f"      {t['train_seconds_this_session'] / 60:.1f} min, {t['seconds_per_step']:.1f} s/step, peak {t['peak_memory_gib']} GiB,"
              f" physical batch {t['physical_batch']}, {t['gpu']}")
    print("\n== Answers")
    for k, a in r["answers"].items():
        print(f"  {k}: without tuples {100 * a['answers_without_tuples_share']:.2f}%, with removed tuples {100 * a['answers_with_drop_share']:.1f}%;"
              f" removed {a['dropped']} of {a['tuples_total']} (not in the text {100 * a['not_in_text_share']:.2f}%);"
              f" tuples per answer {a['tuples_per_answer']:.2f}")
    print("\n== Diversity (first 15 answers)")
    for k, a in r["agreement"].items():
        print(f"  {k}: distinct pair sets {a['distinct_pair_sets']:.2f}, pairwise F1 {a['pairwise_F1']:.3f}, all equal {100 * a['all_same_share']:.0f}%")
    print("\n== Metrics")
    for k, m in r["metrics"].items():
        print(f"  {k}: cF1 {pct(m['cF1'])} [{pct(m['ci'][0])}; {pct(m['ci'][1])}], cPrec {pct(m['cPrecision'])}, cRec {pct(m['cRecall'])},"
              f" pair F1 {pct(m['pair_F1'])}, VA {pct(m['mean_va_quality'])}, matched {m['matched']}, predicted {m['predicted']};"
              f" case-insensitive {pct(m['cF1_ignore_case'])}")
    for k, v in r["subsets15_of_30"].items():
        print(f"  random 15 of 30, {k}: {pct(v['mean'])} ± {pct(v['sd'])} ({pct(v['min'])}–{pct(v['max'])})")
    print("  references:", {k: [pct(x) for x in v] if isinstance(v, list) else pct(v) for k, v in r["references"].items()})
    print("\n== Comparisons")
    for split, cs in r["comparisons"].items():
        for k, d in cs.items():
            print(f"  {split} {k}: {pct(d['cf1_b'])} vs {pct(d['cf1_a'])}, {show(d)}")
    print("\n== VA error on matched pairs")
    for k, groups in r["va_errors"].items():
        for g, v in groups.items():
            print(f"  {k} {g}: pairs {v['pairs']}, valence {v['v_bias']:+.2f} / {v['v_mae']:.2f}, arousal {v['a_bias']:+.2f} / {v['a_mae']:.2f}, VA {pct(v['va_quality'])}")


if __name__ == "__main__":
    main()
