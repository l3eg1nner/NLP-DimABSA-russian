"""Experiment 01: reproduction, arousal shift and a mix of two LLMs on the published answers of nchellwig."""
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
        raise SystemExit(f"{path}: commit {commit[:8]}, expected {expected}")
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
        """Answers of a model in the order of their numbers; each must contain exactly the same IDs as gold."""
        c = self.cfg
        base = self.nch / "results" / f"results_{self.split_dir(split, seed)}" / c["models"][model]
        out = []
        for i in range(c["n_answers"]):
            path = base / f"{t}_{c['lang']}_{c['domain']}_{c['answer_suffix']}_run{i}.jsonl"
            d = records_to_dict(read_jsonl(path), t)
            if d.keys() != self.gold[t, split].keys():
                raise SystemExit(f"ID the IDs do not match gold: {path}")
            out.append(d)
        return out

    def voted(self, answers, t: int, split: str, **kw) -> dict[str, list[tuple]]:
        """Voting and clipping of VA, the same for all variants. Case-sensitive, as in the authors' code."""
        kw = {"ignore_case": False, **kw}
        return clip_va({sid: vote([a[sid] for a in answers], **kw) for sid in self.gold[t, split]})

    def official_score(self, preds, t: int, split: str) -> dict:
        res = score(to_records(preds, t), self.gold_records[t, split], t, self.script)
        if abs(res["cF1"] - fast_cf1(preds, self.gold[t, split])) > 1e-9:
            raise SystemExit("The fast cF1 differs from the official one")
        return res

    def published_diff(self, preds, model: str, t: int, split: str, seed: int, n: int) -> int:
        """Number of sentences that differ from the file produced by the authors' own voting."""
        c = self.cfg
        path = (self.nch / "exported_predictions" / self.split_dir(split, seed) / c["models"][model]
                / str(n) / "sc_no_guided" / f"subtask_{t}" / f"pred_{c['lang']}_{c['domain']}.jsonl")
        published = records_to_dict(read_jsonl(path), t)
        ours = records_to_dict(to_records(preds, t), t)
        return sum(sorted(ours[s]) != sorted(published.get(s, [])) for s in ours.keys() | published.keys())

    def save(self, name: str, preds, t: int) -> None:
        write_jsonl(self.out / "predictions" / f"{name}.jsonl", to_records(preds, t))

    # --- step 1 ---
    def reproduce(self, t: int, answers: dict) -> tuple[dict, dict]:
        """Voting over all answers. Returns the metrics and the predictions."""
        c, res, preds = self.cfg, {}, {}
        n, n10 = c["n_answers"], c["n_answers_submission"]
        variants = [("mistral", n), ("gemma", n), ("gemma", n10)]
        for model, k in variants:
            rows = []
            for seed in c["inference_seeds"]:
                a = answers[model, seed]
                kw = {"threshold": c["threshold"]} if k == n else {}
                p = self.voted(a[:k], t, "test", **kw)
                # Would it matter if repeats within an answer were separate votes, as in the authors' code?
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

    # --- step 2 ---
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
        """Gain in cF1 from the shift when each resample redraws both the reviews of dev (with its own b) and the reviews of test."""
        counts = review_counts(pred, gold)
        # The seed differs from that of the dev resamples: otherwise the two resamplings would not be independent.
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
        """VA quality on matched pairs before and after. Pairs of all inference seeds are averaged together,
        the interval is over reviews, so repeats across seeds do not narrow it."""
        index: dict[str, int] = {}
        for sid in gold:
            index.setdefault(review_id(sid), len(index))
        arr = np.zeros((len(index), 5))  # pairs, quality before, after, arousal error before, after
        for p, q in zip(before, after):
            for sid, g in gold.items():
                row = arr[index[review_id(sid)]]
                for (x, gx), (y, gy) in zip(matched_pairs(p[sid], g), matched_pairs(q[sid], g)):
                    if keep(gx[-2]):
                        row += (1, va_quality(x, gx), va_quality(y, gy), x[-1] - gx[-1], y[-1] - gy[-1])
        total = arr.sum(axis=0)
        if total[0] == 0:
            raise SystemExit("No matched pairs of the chosen polarity: VA quality is undefined")
        w = review_weights(len(arr), self.cfg["n_boot"], self.cfg["bootstrap_seed"]) @ arr
        w = w[w[:, 0] > 0]
        lo, hi = np.quantile((w[:, 2] - w[:, 1]) / w[:, 0], [0.025, 0.975])
        m = total[1:] / total[0]
        return {"pairs_per_seed": total[0] / len(before), "quality_before": m[0], "quality_after": m[1],
                "quality_diff": m[1] - m[0], "ci_low": float(lo), "ci_high": float(hi),
                "arousal_error_before": m[2], "arousal_error_after": m[3]}

    # --- step 3 ---
    def mix(self, t: int, answers: dict, preds_test: dict) -> dict:
        c = self.cfg
        gold = self.gold[t, "test"]
        single = {m: np.stack([review_counts(preds_test[m, s], gold) for s in c["inference_seeds"]])
                  for m in c["models"]}
        res = {}
        for mi, (name, sizes) in enumerate(c["mixes"].items()):
            counts = []  # (seeds, draws, reviews, 3)
            for seed in c["inference_seeds"]:
                rng = np.random.default_rng([c["subset_seed"], t, mi, seed])
                per_seed = []
                for _ in range(c["n_subsets"]):
                    chosen = [answers[m, seed][i] for m, k in sizes.items()
                              for i in rng.choice(c["n_answers"], size=k, replace=False)]
                    per_seed.append(review_counts(self.voted(chosen, t, "test", threshold=c["threshold"]), gold))
                counts.append(per_seed)
                print(f"  ST{t} {name}, inference seed {seed}: done", flush=True)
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
        """All answers of both models from one inference seed, no random draws."""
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
    """Means over variants of cPrecision, cRecall and the number of predictions; input (variants, reviews, 3)."""
    tp, n_pred, n_gold = counts.sum(axis=1).T
    return {"cPrecision": float((tp / np.maximum(n_pred, 1)).mean()), "cRecall": float((tp / n_gold).mean()),
            "n_pred": float(n_pred.mean())}


POLARITY = {"positive": lambda v: v >= 5, "negative": lambda v: v < 5, "all": lambda v: True}


# --- report ---

def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def ci(r: dict) -> str:
    return f"{100 * r['diff']:+.2f} [{100 * r['ci_low']:+.2f}; {100 * r['ci_high']:+.2f}]"


def bounds(r: dict, sign: str = "+") -> str:
    return f"[{100 * r['ci_low']:{sign}.2f}; {100 * r['ci_high']:{sign}.2f}]"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def diagnostics_section(d: dict, sts: list[str], cfg: dict) -> list[str]:
    """d is diagnostics.json written by diagnostics.py; its values are already in percent."""
    k, thr = cfg["shift_min_se_ratio"], [str(h) for h in range(8, 13)]
    L = ["## Diagnostics (scored on test, not used for selection)", "", "### Stricter thresholds for a single Mistral", "",
         "Russian, 15 answers, mean of inference seeds 0–2.", ""]
    L += table(["", *(f"threshold {h}" for h in thr), "15M+15G, threshold 16"],
               [[f"ST{t}", *(f"{d['thresholds'][t]['mistral'][h]:.2f}" for h in thr), f"{d['thresholds'][t]['mix_15M+15G_16']:.2f}"] for t in sts])
    L += ["### 15 Mistral + 15 Gemma, threshold 16 of 30, on eight corpora", "",
          "Inference seed 0. Russian, Ukrainian and Tatar are translations of the same sentences, not three independent confirmations.", ""]
    L += table(["", "Corpus", "15 Mistral", "15 Gemma", "15M+15G", "Mix − Mistral [95%]"],
               [[f"ST{t}", x["corpus"], f"{x['mistral']:.2f}", f"{x['gemma']:.2f}", f"{x['mix']:.2f}",
                 f"{x['diff']:+.2f} [{x['ci_low']:+.2f}; {x['ci_high']:+.2f}]"] for t in sts for x in d["corpora"][t]])
    L += ["### Transfer of the arousal constant from dev to test", "",
          f"Gemma, inference seed 0, `b` from dev of the same corpus. Rule: abs(b) > {k} SE.", ""]
    return L + table(["", "Corpus", "b (dev)", "SE", "Rule passed", "Arousal error on test", "cF1 before", "cF1 after", "Gain"],
                     [[f"ST{x['subtask']}", x["corpus"], f"{x['b']:+.3f}", f"{x['se']:.3f}", "yes" if abs(x["b"]) > k * x["se"] else "no",
                       f"{x['arousal_error_test']:+.3f}", f"{x['before']:.2f}", f"{x['after']:.2f}", f"{x['after'] - x['before']:+.2f}"]
                      for x in d["shift"]])


def build_report(m: dict, cfg: dict, diag: dict) -> str:
    seeds, exp, sts = cfg["inference_seeds"], cfg["expected_percent"], [str(t) for t in cfg["subtasks"]]
    n, n10, lead = cfg["n_answers"], cfg["n_answers_submission"], cfg["leader_percent"]
    L = ["# 01. Published answers of nchellwig: result tables", "",
         "Generated by `run.py`; all numbers: `metrics.json`, `diagnostics.json`.",
         f"Corpus {cfg['lang']}-{cfg['domain']}, no guided decoding. cF1 × 100, official evaluator. 95% intervals: paired bootstrap over reviews, "
         f"{cfg['n_boot']} resamples. The seeds are inference seeds of one trained model.", "", "## Reproduction", ""]
    rows = []
    for t in sts:
        for key, name in ((f"test_mistral_{n}", f"test, Mistral, {n} answers"), (f"test_gemma_{n}", f"test, Gemma, {n} answers"),
                          (f"test_gemma_{n10}", f"test, Gemma, {n10} answers")):
            r, e = m["step1"][t][key], exp.get(key, {}).get(t)
            rows.append([f"ST{t}", name, *(pct(x["cF1"]) for x in r["per_seed"]), f"**{pct(r['mean'])}**", f"{e:.2f}" if e else "—",
                         sum(x["sentences_differ_from_published"] for x in r["per_seed"])])
        d = m["step2"][t]["dev"]
        rows.append([f"ST{t}", f"dev, Gemma, {n} answers", pct(d["cF1"]), *["—"] * (len(seeds) - 1), f"**{pct(d['cF1'])}**",
                     f"{exp['dev_gemma_15'][t]:.2f}", d["sentences_differ_from_published"]])
    L += table(["", "System", *(f"seed {s}" for s in seeds), "Mean", "Published", "Sentences that differ from the authors' files"], rows)
    L += ["## Arousal shift of Gemma: constant from dev, scored on test", ""]
    L += table(["", "b (dev)", "SE", "Pairs on dev", f"abs(b) > {cfg['shift_min_se_ratio']} SE", "Before", "After", "Gain [95%], fixed b", "95% with the error of b"],
               [[f"ST{t}", f"{e['b']:.3f}", f"{e['se']:.3f}", e["n_pairs"], "yes" if e["rule_passed"] else "no", pct(g["cf1_a"]), pct(g["cf1_b"]), ci(g),
                 bounds(m["step2"][t]["joint_ci_mean_over_seeds"])]
                for t in sts for e, g in [(m["step2"][t]["estimate"], m["step2"][t]["gain_mean_over_seeds"])]])
    L += ["The test answers come from a model trained on train+dev, while `b` is estimated for a model trained on train only.", "",
          "By gold polarity, matched test pairs only, mean over seeds. VA quality: 1 − distance / √128, in percent.", ""]
    names = {"positive": "valence ≥ 5", "negative": "valence < 5", "all": "all"}
    L += table(["", "Polarity", "Pairs per seed", "Quality before", "Quality after", "Difference [95%]", "Arousal error on dev", "on test before", "on test after"],
               [[f"ST{t}", names[k], f"{r['pairs_per_seed']:.1f}", pct(r["quality_before"]), pct(r["quality_after"]), ci({**r, "diff": r["quality_diff"]}),
                 f"{d['arousal_error_before']:+.3f} ({d['pairs_per_seed']:.0f} pairs)", f"{r['arousal_error_before']:+.3f}", f"{r['arousal_error_after']:+.3f}"]
                for t in sts for k, r in m["step2"][t]["polarity_test"].items() for d in [m["step2"][t]["polarity_dev_before"][k]]])
    mf = cfg["mix_full"]
    L += ["## Mix of Mistral and Gemma", "",
          f"15 votes: threshold {cfg['threshold']}, {cfg['n_subsets']} random draws of answers per inference seed, cF1 averaged over the draws. "
          f"30 votes: all answers of both models, threshold {mf['threshold']}.", ""]
    L += table(["", "Mix", "cF1", "SD between draws", "15 Mistral", "Mix − Mistral [95%]", "15 Gemma", "Mix − Gemma [95%]"],
               [[f"ST{t}", name, pct(r["mean"]), sd, pct(r["vs_mistral"]["cf1_a"]), ci(r["vs_mistral"]), pct(r["vs_gemma"]["cf1_a"]), ci(r["vs_gemma"])]
                for t in sts for name, r, sd in [*((k, r, f"{100 * r['std_between_subsets']:.2f}") for k, r in m["step3"][t].items()),
                                                 (mf["name"], m["step3_full"][t], "—")]])
    rows = []
    for t in sts:
        mixes, full = m["step3"][t], m["step3_full"][t]
        first = next(iter(mixes.values()))["breakdown"]
        rows += [[f"ST{t}", name, pct(b["cPrecision"]), pct(b["cRecall"]), f"{b['n_pred']:.0f}"]
                 for name, b in (("15 Mistral", first["mistral"]), ("15 Gemma", first["gemma"]),
                                 *((k, r["breakdown"]["mix"]) for k, r in mixes.items()), (mf["name"], full["breakdown"]))]
    L += table(["", "System", "cPrecision", "cRecall", "Predicted tuples"], rows)
    L += table(["", "Best published result (PAI)", f"{mf['name']}, mean of seeds", "95% of the mix"],
               [[f"ST{t}", f"{lead[t]:.2f}", pct(r["mean"]), bounds(r["cF1_ci"], "")] for t in sts for r in [m["step3_full"][t]]])
    return "\n".join(L + diagnostics_section(diag, sts, cfg))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true",
                    help="few draws, results go to a temporary folder")
    args = ap.parse_args()
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    out = HERE
    if args.quick:
        cfg.update(n_subsets=3, n_boot=200)
        out = Path(tempfile.mkdtemp(prefix="exp01_quick_"))
    (out / "predictions").mkdir(exist_ok=True)

    if not (HERE / "diagnostics.json").is_file():
        raise SystemExit("diagnostics.json not found: run diagnostics.py first")
    diag = json.loads((HERE / "diagnostics.json").read_text(encoding="utf-8"))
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
    print(f"Done: {out / 'report.md'}")


if __name__ == "__main__":
    main()
