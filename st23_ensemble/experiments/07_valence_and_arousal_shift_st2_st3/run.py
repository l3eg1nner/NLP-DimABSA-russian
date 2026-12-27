"""Experiment 07: shift of valence and arousal in the systems of experiment 06. No GPU needed.

run.py dev   reads answers on dev only, computes both shift constants, writes decisions.json.
run.py test  applies the existing decisions.json to test, writes metrics.json, upper_bound.json, predictions/ and report.md.

Runs, voting and scoring come from run.py of experiment 06 (e6) and, through it, 05 (e5). The inputs, bootstrap seeds
and the threshold of three standard errors come from config.json of experiment 06.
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
_spec.loader.exec_module(e6)  # this also adds src to sys.path
e5 = e6.e5

from dimabsa.analysis import perfect  # noqa: E402
from dimabsa.bootstrap import bootstrap_diff_counts, review_counts, review_weights  # noqa: E402
from dimabsa.data import review_id, write_jsonl  # noqa: E402
from dimabsa.evaluate import D_MAX, fast_cf1, matched_pairs, to_records, va_quality  # noqa: E402
from dimabsa.shift import AROUSAL, VALENCE, apply_va_shift, bootstrap_shift, estimate_shift  # noqa: E402

FIELDS = {"valence": VALENCE, "arousal": AROUSAL}
# Variant → the constants it uses (if they passed the rule) and its title.
VARIANTS = {"without_shift": (), "arousal": ("arousal",), "both": ("valence", "arousal")}
TITLES = {"without_shift": "No shift", "arousal": "Arousal only", "both": "Valence and arousal"}


# ---------- Shift ----------
def used(decision: dict, variant: str) -> list[str]:
    """Constants active in a variant: those it uses that passed the rule on dev."""
    return [k for k in VARIANTS[variant] if decision[k]["apply"]]


def shifted(pred: dict, decision: dict, variant: str) -> dict:
    keys = used(decision, variant)
    return apply_va_shift(pred, *(decision[k]["b"] if k in keys else 0.0 for k in FIELDS))


def loo_shifted(pred: dict, gold: dict, subtask: int, keys: list[str]) -> dict:
    """Shift with the constants keys, estimated for each review on the other reviews."""
    out = {}
    for r in dict.fromkeys(map(review_id, gold)):
        rest = {s: g for s, g in gold.items() if review_id(s) != r}
        b = [estimate_shift({s: pred[s] for s in rest}, rest, subtask, f, n_boot=100)["b"] if k in keys else 0.0  # the error is not needed
             for k, f in FIELDS.items()]
        out.update(apply_va_shift({s: pred[s] for s in gold if review_id(s) == r}, *b))
    return out


def boot_cf1_shifted(pred: dict, gold: dict, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """cF1 on bootstrap resamples of test; b[i] is the pair (b_v, b_a) re-estimated on the i-th resample of reviews from dev."""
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
    """Pairs matched with gold, separately for gold valence ≥ 5 and < 5: mean errors prediction − gold and the quality of VA."""
    out = {}
    for name, positive in (("positive", True), ("negative", False)):
        pairs = [(p, q) for s, g in gold.items() for p, q in matched_pairs(pred[s], g) if (q[VALENCE] >= 5) is positive]
        out[name] = {"n_pairs": len(pairs)}
        if pairs:
            out[name] |= {f"{k}_error": float(np.mean([p[f] - q[f] for p, q in pairs])) for k, f in FIELDS.items()}
            out[name]["va_quality"] = float(np.mean([va_quality(p, q) for p, q in pairs]))
    return out


# ---------- Steps ----------
class Experiment(e6.Experiment):
    def __init__(self, cfg: dict):
        folder = ROOT / cfg["exp06"]
        raw = {k: (folder / f"{k}.json").read_bytes() for k in ("config", "decisions", "metrics")}
        old = {k: json.loads(x) for k, x in raw.items()}
        super().__init__({**old["config"], "groups": {g: old["config"]["groups"][g] for g in cfg["groups"]}, "comparisons": []})
        if old["decisions"]["inputs"] != old["metrics"]["inputs"] or old["decisions"]["inputs"]["runs"] != self.inputs["runs"]:
            raise SystemExit(f"{folder}: decisions.json and metrics.json were computed from different inputs or not from these runs")
        self.cfg07, self.old_decisions, self.old_metrics = cfg, old["decisions"]["systems"], old["metrics"]["test"]["systems"]
        self.inputs |= {"config_sha256": e5.config_sha(cfg), "exp06": {f"{k}_sha256": e5.sha(x) for k, x in raw.items()}}

    def decide(self, preds: dict, gold: dict) -> dict:
        """Constants of each system on dev of its subtask and cF1 on dev, where the constants for each review are estimated without it."""
        c, systems, counts = self.cfg, {}, {}
        for n, p in preds.items():
            t, x = self.subtask[n], {}
            for k, f in FIELDS.items():
                e = estimate_shift(p, gold[t], t, f, n_boot=c["n_boot"], seed=c["bootstrap_seed_dev"])
                x[k] = {**e, "apply": e5.shift_passes(e["b"], e["se"], c["shift_min_se_ratio"])}
            if not e5.same(e5.rounded(x["arousal"]), {k: self.old_decisions[n][k] for k in x["arousal"]}):
                raise SystemExit(f"{n}: the arousal shift differs from decisions.json of experiment 06")
            loo = {v: loo_shifted(p, gold[t], t, used(x, v)) for v in VARIANTS}
            counts[n] = {v: review_counts(q, gold[t]) for v, q in loo.items()}
            systems[n] = {**x, "dev_cF1": {v: fast_cf1(q, gold[t]) for v, q in loo.items()}}
        # The interval of the gain on dev does not include the error of the constants.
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
        """Metrics and predictions. Decisions are taken from decisions; on dev they are only verified."""
        c = self.cfg
        if decisions.get("inputs") != self.inputs:
            raise SystemExit("decisions.json was computed from other input files or with another config.json:\n"
                             + "\n".join(e5.changed(decisions.get("inputs", {}), self.inputs)))
        decided = {k: x for k, x in decisions.items() if k != "inputs"}
        _, dev_gold, dev_preds = self.load("dev")
        if not e5.same(decided, self.decide(dev_preds, dev_gold)):
            raise SystemExit("decisions.json does not match the computation on the same dev answers: the file was edited by hand "
                             "or the code changed after the dev step")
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
                raise SystemExit(f"{n}: some dev resamples have no matched pairs, the error of the shift cannot be estimated")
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
        """The variants "without_shift" and "arousal" must give the cF1 from metrics.json of experiment 06."""
        for v, state in (("without_shift", "without_shift"), ("arousal", "final")):
            for n, r in official[v].items():
                want = self.old_metrics[n][state]["cF1"]
                if abs(r["cF1"] - want) > 1e-7:
                    raise SystemExit(f"{n}, {v}: cF1 {100 * r['cF1']:.4f} differs from experiment 06: {100 * want:.4f}")


def upper_bound(exp: Experiment, preds: dict[str, tuple[int, dict]]) -> dict:
    """cF1 of the final ST3 predictions as they are and with the gold category on every matched (aspect, opinion) pair. Diagnostic only."""
    gold = exp.load("test")[1]
    return e5.rounded({name: {"cF1": fast_cf1(p, gold[t]), "cF1_perfect_category": fast_cf1(perfect(p, gold[t], category=True), gold[t])}
                       for name, (t, p) in preds.items() if t == 3})


# ---------- Report ----------
def title(exp: Experiment, g: str) -> str:
    t = exp.cfg["groups"][g]["title"]
    return f"**{t}**" if g in exp.cfg07["main_groups"] else t


def system_titles(exp: Experiment) -> dict[str, str]:
    return {n: exp.cfg["groups"][g]["title"] + (f" ({'+'.join(exp.members[n])})" if len(names) > 1 else "")
            for g, names in exp.groups.items() for n in names}


def dev_tables(exp: Experiment, d: dict) -> list[str]:
    L = e5.table(["System", "Pairs", "b_v", "SE", "Valence shift", "b_a", "SE", "Arousal shift", *(f"cF1: {x.lower()}" for x in TITLES.values())],
                 [[t, (x := d["systems"][n])["valence"]["n_pairs"],
                   *(y for k in FIELDS for y in (f"{x[k]['b']:+.3f}", f"{x[k]['se']:.3f}", e5.shift_cell(x[k]))),
                   *(e5.pct(x["dev_cF1"][v]) for v in VARIANTS)] for n, t in system_titles(exp).items()])
    L += ["cF1 on dev: the constants for each review are estimated on the other reviews; test uses the constants from the whole dev set.", ""]
    L += e5.table(["System", "cF1: arousal only", "cF1: both shifts", "Gain [95%]"],
                  [[exp.cfg["groups"][g]["title"], *(e5.pct(x["dev_cF1"][v]) for v in ("arousal", "both")), e5.dif(x["both_minus_arousal"])]
                   for g, x in d["groups"].items()])
    return L + ["The dev interval of the gain does not include the error of the constants.", ""]


def build_report(exp: Experiment, m: dict, bound: dict) -> str:
    c, groups, pol = exp.cfg, m["test"]["groups"], m["diagnostics_not_for_selection"]["polarity"]
    L = ["# 07. Valence and arousal shift, ST2 and ST3: result tables", "",
         "Generated by `run.py test`. Decisions on dev: `decisions.json`; all numbers: `metrics.json`.",
         f"cF1 × 100, official evaluator. 95% intervals: bootstrap over reviews, {c['n_boot']} resamples, including the error of both constants, "
         "but not the variation between training runs. The systems of experiments 04 and 05 are means of two seed pairs.", "", "## Results, test", ""]
    L += e5.table(["System", "Variant", "cF1 [95%]", "cPrec", "cRec"],
                  [[title(exp, g), f"**{TITLES[v]}**" if v == "both" else TITLES[v], f"**{e5.val(r)}**" if v == "both" else e5.val(r),
                    e5.pct(r["cPrecision"]), e5.pct(r["cRecall"])] for g, x in groups.items() for v, r in x["variants"].items()])
    L += ["Published results: " + ", ".join(f"{k} {v:.2f}" for k, v in c["references_percent"].items()) + ".", "", "## Comparisons, test", ""]
    L += e5.table(["System", "**Both shifts − arousal only**", "Both shifts − no shift"],
                  [[title(exp, g), f"**{e5.dif(x['both_minus_arousal'])}**", e5.dif(x["both_minus_without_shift"])] for g, x in groups.items()])
    L += ["## Dev: constants", "", *dev_tables(exp, m["decisions"]),
          "## Effect by gold polarity (diagnostic, not used for selection)", "",
          "Test pairs matched with gold. Error: mean of prediction − gold; VA quality: 1 − distance / √128. "
          "\"A → B\": arousal shift only → both shifts.", ""]

    def arrow(n, sign, key, fmt):
        return " → ".join(format(pol[n][v][sign][key], fmt) for v in ("arousal", "both"))
    L += e5.table(["System", "Gold valence", "Pairs", "Valence error", "Arousal error", "VA quality"],
                  [[t, name, k, *([arrow(n, sign, "valence_error", "+.3f"), arrow(n, sign, "arousal_error", "+.3f"),
                                   arrow(n, sign, "va_quality", ".4f")] if k else ["—"] * 3)]
                   for n, t in system_titles(exp).items() for sign, name in (("positive", "≥ 5"), ("negative", "< 5"))
                   for k in [pol[n]["both"][sign]["n_pairs"]]])
    L += ["## Upper bound with perfect categories (diagnostic, not used for selection)", "",
          "Both shifts; the category of every matched (aspect, opinion) pair is replaced by the gold one. Stored in `upper_bound.json`.", ""]
    L += e5.table(["Predictions", "cF1", "cF1, perfect categories"],
                  [[f"`{name}`", e5.pct(x["cF1"]), e5.pct(x["cF1_perfect_category"])] for name, x in bound.items()])
    return "\n".join(L)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("dev", "test"))
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--out", type=Path, default=HERE, help="where to write the results")
    args = parser.parse_args(argv)
    path = args.out / "decisions.json"
    if args.step == "test" and not path.is_file():
        raise SystemExit(f"{path} not found: run `run.py dev` first. Test is not scored without decisions made on dev")
    exp = Experiment(json.loads(args.config.read_text(encoding="utf-8")))
    if args.step == "dev":
        text = e5.dump(exp.dev())
        if path.is_file() and not e5.same(json.loads(path.read_text(encoding="utf-8")), json.loads(text)):
            raise SystemExit(f"{path} exists and differs from the new computation, not overwriting it")
        args.out.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            path.write_text(text, encoding="utf-8")
        print("\n".join(dev_tables(exp, json.loads(text))))
        print(f"Decisions: {path}")
        return
    metrics, preds = exp.test(json.loads(path.read_text(encoding="utf-8")))
    bound = upper_bound(exp, preds)
    report = build_report(exp, metrics, bound)
    folder = args.out / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (subtask, p) in preds.items():
        write_jsonl(folder / f"{name}.jsonl", to_records(p, subtask))
    (args.out / "metrics.json").write_text(e5.dump(metrics), encoding="utf-8")
    (args.out / "upper_bound.json").write_text(e5.dump(bound), encoding="utf-8")
    (args.out / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
