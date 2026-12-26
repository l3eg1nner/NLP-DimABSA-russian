"""Experiment 06: joint vote of the eight models of experiments 03 (ST2) and 05 (ST3). No GPU needed.

run.py dev   reads answers on dev only, computes the shift constants, writes decisions.json.
run.py test  applies the existing decisions.json to test, writes metrics.json, predictions/ and report.md.

Reading of runs, voting, shift and bootstrap come from experiments/05_mistral_gemma_ensemble_st3/run.py (e5).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("exp05_for_06", ROOT / "experiments/05_mistral_gemma_ensemble_st3/run.py")
e5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e5)  # this also adds src to sys.path

from dimabsa.bootstrap import review_counts, review_weights  # noqa: E402
from dimabsa.data import load_gold, records_to_dict, review_id, write_jsonl  # noqa: E402
from dimabsa.evaluate import fast_cf1, score, to_records  # noqa: E402
from dimabsa.shift import apply_arousal_shift, bootstrap_arousal_shift, estimate_arousal_shift  # noqa: E402

SUBTASKS = (2, 3)
STATES = ("without_shift", "final")


# ---------- Voting ----------
def pair(t: tuple) -> tuple[str, str]:
    """The (aspect, opinion) pair ignoring case; works for tuples of ST2 and ST3."""
    return t[0].lower(), t[-3].lower()


def st3_as_pairs(answer: dict[str, list[tuple]]) -> dict[str, list[tuple]]:
    """ST3-answer as an ST2 answer: without the category, each pair once, VA of its repeats averaged."""
    out = {}
    for sid, tuples in answer.items():
        found: dict[tuple, list[tuple]] = {}
        for t in tuples:
            found.setdefault(pair(t), []).append(t)
        out[sid] = [(ts[0][0], ts[0][-3], mean(t[-2] for t in ts), mean(t[-1] for t in ts)) for ts in found.values()]
    return out


def add_category(pairs: dict[str, list[tuple]], st3: list[dict]) -> dict[str, list[tuple]]:
    """Category of a pair: the one with more ST3 answers; ties go to the first in alphabetical order, spelling as first encountered."""
    out = {}
    for sid, tuples in pairs.items():
        votes: dict[tuple, Counter] = {}
        spelling: dict[str, str] = {}
        for answer in st3:
            for t in answer[sid]:
                spelling.setdefault(t[1].lower(), t[1])
            for key, category in {(pair(t), t[1].lower()) for t in answer[sid]}:
                votes.setdefault(key, Counter())[category] += 1
        out[sid] = []
        for t in tuples:
            if pair(t) not in votes:
                raise ValueError(f"{sid}: the pair {pair(t)} has no ST3 votes, there is no source for its category")
            n = votes[pair(t)]
            out[sid].append((t[0], spelling[min(n, key=lambda c: (-n[c], c))], *t[1:]))
    return out


def build_system(subtask: int, models: list[str], answers: dict[int, dict[str, list[dict]]], vote: str) -> dict[str, list[tuple]]:
    """Vote over all answers of the models; the threshold is a strict majority. answers: {subtask: {model: answers}}.

    vote — what is voted for: "pair" is the (aspect, opinion) pair (for ST3 the category is chosen afterwards),
    "tuple" — the (aspect, category, opinion) triple, as in experiment 05.
    """
    st3 = [a for m in models if m in answers[3] for a in answers[3][m]]
    if vote == "tuple":
        if subtask != 3 or any(m not in answers[3] for m in models):
            raise ValueError(f"Only ST3 models in subtask 3 can vote for the triple, not {models} in subtask {subtask}")
        return e5.vote_pool(st3)
    if vote != "pair":
        raise ValueError(f"vote must be pair or tuple, got {vote!r}")
    pool = [st3_as_pairs(a) if m in answers[3] else a for m in models for a in (answers[3].get(m) or answers[2][m])]
    pairs = e5.vote_pool(pool)
    return pairs if subtask == 2 else add_category(pairs, st3)


def pair_quality(pred: dict, gold: dict) -> dict:
    """Detection of (aspect, opinion) pairs without VA and category; repeats of a pair in a sentence are counted once."""
    sets = [({pair(t) for t in pred[s]}, {pair(t) for t in g}) for s, g in gold.items()]
    hit, n, m = (sum(x) for x in zip(*((len(p & g), len(p), len(g)) for p, g in sets)))
    return {"matched": hit, "predicted": n, "gold": m, "P": hit / n if n else 0.0, "R": hit / m, "F1": 2 * hit / (n + m)}


# ---------- Steps ----------
class Experiment:
    def __init__(self, cfg: dict):
        self.cfg, self.official = cfg, ROOT / cfg["official_repo"]
        commit = subprocess.run(["git", "-C", str(self.official), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if commit != cfg["official_commit"]:
            raise SystemExit(f"{self.official}: commit {commit or 'unknown'}, expected {cfg['official_commit']}")
        # System name → subtask and models; groups of two systems (mean over seeds) get a number.
        self.members = {g if len(x["systems"]) == 1 else f"{g}_{i}": s
                        for g, x in cfg["groups"].items() for i, s in enumerate(x["systems"])}
        self.groups = {g: [g] if len(x["systems"]) == 1 else [f"{g}_{i}" for i in range(len(x["systems"]))] for g, x in cfg["groups"].items()}
        self.subtask, self.vote = ({n: cfg["groups"][g][k] for g, names in self.groups.items() for n in names} for k in ("subtask", "vote"))
        self.files, self.source, runs, previous = {}, {}, {}, {}
        for t in SUBTASKS:
            src = cfg["sources"][str(t)]
            raw = {k: (ROOT / src[k]).read_bytes() for k in ("config", "metrics")}
            source_cfg = {**json.loads(raw["config"]), "n_sentences": cfg["n_sentences"]}
            self.source[t] = json.loads(raw["metrics"])
            files, info = e5.find_runs(ROOT / src["runs_dir"], source_cfg)
            if info != self.source[t]["inputs"]["runs"]:
                raise SystemExit(f"ST{t}: the runs differ from those used to compute {src['metrics']}:\n"
                                 + "\n".join(e5.changed(self.source[t]["inputs"]["runs"], info)))
            self.files[t] = {src["models"][r]: (f, info[r]["n_samples"]) for r, f in files.items()}
            runs |= {src["models"][r]: x for r, x in info.items()}
            previous[f"st{t}"] = {f"{k}_sha256": e5.sha(b) for k, b in raw.items()}
        self.inputs = {"config_sha256": e5.config_sha(cfg), "official_commit": commit, "runs": runs, "previous": previous}

    def load(self, split: str) -> tuple[dict, dict, dict]:
        """Gold records, gold as tuples and predictions of all systems on one split."""
        c = self.cfg
        records = {t: load_gold(self.official / "task-dataset" / "track_a", t, c["lang"], c["domain"], split) for t in SUBTASKS}
        if len(records[2]) != c["n_sentences"][split]:
            raise SystemExit(f"{split}: gold has {len(records[2])} sentences, expected {c['n_sentences'][split]}")
        if [(r["ID"], r["Text"]) for r in records[2]] != [(r["ID"], r["Text"]) for r in records[3]]:
            raise SystemExit(f"{split}: the sentences of ST2 and ST3 differ, the votes cannot be combined")
        answers = {t: {m: e5.load_answers(f, split, n, records[t], t)[:c["n_answers"]] for m, (f, n) in self.files[t].items()}
                   for t in SUBTASKS}
        preds = {n: build_system(self.subtask[n], models, answers, self.vote[n]) for n, models in self.members.items()}
        return records, {t: records_to_dict(r, t) for t, r in records.items()}, preds

    def official_score(self, name: str, pred: dict, records: dict, gold: dict) -> dict:
        t = self.subtask[name]
        res = score(to_records(pred, t), records[t], t, self.official / "evaluation_script" / "metrics_subtask_1_2_3.py")
        if abs(res["cF1"] - fast_cf1(pred, gold[t])) > 1e-9:
            raise SystemExit(f"{name}: the fast cF1 differs from the official one")
        return res

    def decide(self, preds: dict, gold: dict) -> dict:
        """Shift constant of each system on dev of its subtask and dev scores; with the shift, `b` for each review is estimated without it."""
        c, out = self.cfg, {}
        for n, p in preds.items():
            t = self.subtask[n]
            e = estimate_arousal_shift(p, gold[t], t, n_boot=c["n_boot"], seed=c["bootstrap_seed_dev"])
            out[n] = {**e, "apply": e5.shift_passes(e["b"], e["se"], c["shift_min_se_ratio"]),
                      "dev_cF1_without_shift": fast_cf1(p, gold[t]),
                      "dev_cF1_shift_leave_one_review_out": fast_cf1(e5.loo_shifted(p, gold[t], t), gold[t])}
        return e5.rounded(out)

    def dev(self) -> dict:
        records, gold, preds = self.load("dev")
        for n, p in preds.items():
            self.official_score(n, p, records, gold)
        return {"inputs": self.inputs, "systems": self.decide(preds, gold)}

    def test(self, decisions: dict) -> tuple[dict, dict[str, tuple[int, dict]]]:
        """Metrics and predictions. Decisions are taken from decisions; on dev they are only verified."""
        c = self.cfg
        if decisions.get("inputs") != self.inputs:
            raise SystemExit("decisions.json was computed from other input files or with another config.json:\n"
                             + "\n".join(e5.changed(decisions.get("inputs", {}), self.inputs)))
        _, dev_gold, dev_preds = self.load("dev")
        shifts = decisions.get("systems")
        if not e5.same(shifts, self.decide(dev_preds, dev_gold)):
            raise SystemExit("decisions.json does not match the computation on the same dev answers: the file was edited by hand "
                             "or the code changed after the dev step")
        records, gold, raw = self.load("test")
        fixed = {n: apply_arousal_shift(p, shifts[n]["b"]) if shifts[n]["apply"] else p for n, p in raw.items()}
        self.check_previous(raw, fixed, gold)

        official = {s: {n: self.official_score(n, p, records, gold) for n, p in ps.items()} for s, ps in zip(STATES, (raw, fixed))}
        w = review_weights(len(set(map(review_id, gold[2]))), c["n_boot"], c["bootstrap_seed_test"])
        boot: dict[str, dict] = {s: {} for s in STATES}
        for n, p in raw.items():
            t = self.subtask[n]
            boot["without_shift"][n] = boot["final"][n] = e5.boot_cf1(review_counts(p, gold[t]), w)
            if shifts[n]["apply"]:
                b = bootstrap_arousal_shift(dev_preds[n], dev_gold[t], t, n_boot=c["n_boot"], seed=c["bootstrap_seed_dev"])
                if len(b) != c["n_boot"]:
                    raise SystemExit(f"{n}: some dev resamples have no matched pairs, the error of b cannot be estimated")
                boot["final"][n] = e5.boot_cf1_shifted(p, gold[t], w, b)
        scores = {s: e5.Scores({n: r["cF1"] for n, r in official[s].items()}, boot[s]) for s in STATES}

        def group(names):
            return {"n_pred": mean(sum(map(len, raw[n].values())) for n in names), "systems": names,
                    "shift_applied": [shifts[n]["apply"] for n in names],
                    **{s: {**scores[s].value(names), **{k: mean(official[s][n][k] for n in names) for k in ("cPrecision", "cRecall")}}
                       for s in STATES}}
        metrics = e5.rounded({
            "config": c, "inputs": self.inputs, "decisions": shifts,
            "test": {"groups": {g: group(names) for g, names in self.groups.items()},
                     "systems": {n: {s: official[s][n] for s in STATES} for n in raw},
                     "comparisons": [{**x, **{s: e5.difference(scores[s], self.groups[x["new"]], scores[s], self.groups[x["base"]])
                                              for s in STATES}} for x in c["comparisons"]]},
            "diagnostics_not_for_selection": {
                "pairs": {n: pair_quality(p, gold[self.subtask[n]]) for n, p in raw.items()},
                "category": {n: e5.category_diagnostic(p, gold[3]) for n, p in raw.items() if self.subtask[n] == 3}}})
        # Predictions of the systems of 04 and 05 are already in their folders.
        old = {n for src in c["sources"].values() for n in self.groups[src["main_group"]]}
        new = [n for n in raw if n not in old]
        out = {f"dev_{n}": (self.subtask[n], dev_preds[n]) for n in new} | {f"test_{n}": (self.subtask[n], raw[n]) for n in new}
        return metrics, out | {f"test_{n}_shifted": (self.subtask[n], fixed[n]) for n in new if shifts[n]["apply"]}

    def check_previous(self, raw: dict, fixed: dict, gold: dict) -> None:
        """The main systems of 04 and 05 recomputed from the answers must give the cF1 from the committed metrics.json."""
        for t in SUBTASKS:
            src = self.cfg["sources"][str(t)]
            for state, ps in zip(STATES, (raw, fixed)):
                got = mean(fast_cf1(ps[n], gold[t]) for n in self.groups[src["main_group"]])
                want = self.source[t]["test"]["main"][state]["cF1"]
                if abs(got - want) > 1e-7:
                    raise SystemExit(f"{src['main_group']}, {state}: the recomputed cF1 {100 * got:.4f} differs from {src['metrics']}: "
                                     f"{100 * want:.4f}")


# ---------- Report ----------
def dev_table(exp: Experiment, d: dict) -> list[str]:
    rows = []
    for g, names in exp.groups.items():
        for n in names:
            x, v = d[n], len(exp.members[n]) * exp.cfg["n_answers"]
            rows.append([f"{exp.cfg['groups'][g]['title']} ({'+'.join(exp.members[n])})", v, v // 2 + 1, e5.pct(x["dev_cF1_without_shift"]),
                         e5.pct(x["dev_cF1_shift_leave_one_review_out"]), f"{x['b']:+.3f}", f"{x['se']:.3f}", x["n_pairs"], e5.shift_cell(x)])
    return e5.table(["System", "Votes", "Threshold", "cF1 without shift", "cF1 with shift*", "b", "SE", "Pairs", "Shift applied"], rows) + [
        "\\* `b` for each review is estimated on the other reviews; test uses `b` from the whole dev set.", ""]


def build_report(exp: Experiment, m: dict) -> str:
    c, t, diag = m["config"], m["test"], m["diagnostics_not_for_selection"]
    title = {g: x["title"] for g, x in c["groups"].items()}
    L = ["# 06. Joint ensemble of eight models, ST2 and ST3: result tables", "",
         "Generated by `run.py test`. Decisions on dev: `decisions.json`; all numbers: `metrics.json`.",
         f"cF1 × 100, official evaluator. 95% intervals: bootstrap over reviews, {c['n_boot']} resamples; with the shift they include the error of "
         "`b`, but not the variation between training runs. M: Mistral, G: Gemma, 0 and 1: training seeds, `t`: models trained for ST3. "
         "The control and the systems of experiments 04 and 05 are means of two systems.", "", "## Results, test", ""]
    L += e5.table(["System", "Without shift [95%]", "**With arousal shift [95%]**", "cPrec / cRec without shift", "cPrec / cRec with shift", "Tuples"],
                  [[f"**{title[g]}**" if "main:" in title[g] else title[g], e5.val(x["without_shift"]),
                    f"**{e5.val(x['final'])}**" + ("" if all(x["shift_applied"]) else
                                          " (shift applied to part of the systems)" if any(x["shift_applied"]) else " (shift not applied)"),
                    *(f"{e5.pct(x[s]['cPrecision'])} / {e5.pct(x[s]['cRecall'])}" for s in STATES), f"{x['n_pred']:g}"]
                   for g, x in t["groups"].items()])
    L += ["Published results: " + ", ".join(f"{k} {v:.2f}" for k, v in c["references_percent"].items()) + ".", "", "## Comparisons, test", ""]
    L += e5.table(["Question", "Comparison", "**Both with shift**", "**Interval above zero**", "Both without shift"],
                  [[x["question"], f"{title[x['new']]} − {title[x['base']]}", f"**{e5.dif(x['final'])}**",
                    f"**{'yes' if x['final']['ci_low'] > 0 else 'no'}**", e5.dif(x["without_shift"])] for x in t["comparisons"]])
    L += ["## Dev: constants", "", *dev_table(exp, m["decisions"]), "## Pairs and categories (diagnostic, not used for selection)", "",
          "(aspect, opinion) pairs without VA and category. Category accuracy is computed over the matched pairs. It is not comparable between "
          "voting for the triple and voting for the pair, because the former filters out pairs with a disputed category.", ""]
    cat = diag["category"]
    L += e5.table(["System", "Matched / predicted / gold", "P", "R", "F1", "Category accuracy"],
                  [[f"{title[g]} ({'+'.join(exp.members[n])})", f"{(x := diag['pairs'][n])['matched']} / {x['predicted']} / {x['gold']}",
                    e5.pct(x["P"]), e5.pct(x["R"]), e5.pct(x["F1"]),
                    e5.pct(cat[n]["category_accuracy"]) if n in cat and cat[n]["n_pair_matched"] else "—"]
                   for g, names in exp.groups.items() for n in names])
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
        print("\n".join(dev_table(exp, json.loads(text)["systems"])))
        print(f"Decisions: {path}")
        return
    metrics, preds = exp.test(json.loads(path.read_text(encoding="utf-8")))
    report = build_report(exp, metrics)
    folder = args.out / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.jsonl"):
        old.unlink()
    for name, (subtask, p) in preds.items():
        write_jsonl(folder / f"{name}.jsonl", to_records(p, subtask))
    (args.out / "metrics.json").write_text(e5.dump(metrics), encoding="utf-8")
    (args.out / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
