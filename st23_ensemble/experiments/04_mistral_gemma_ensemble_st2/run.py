"""Experiment 04: the final ST2 system built from the answers of experiment 03. No GPU needed.

run.py dev   reads the parsed answers on dev only, computes the shift constants and decisions, writes decisions.json.
run.py test  applies the existing decisions.json to test, writes metrics.json, predictions/ and report.md.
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
# RunConfig fields (src/llm_sft/config.py) that must be the same for Mistral and Gemma.
SHARED_TRAIN = ("backend", "lora_r", "lora_alpha", "learning_rate", "effective_batch", "epochs", "data_mode", "data_commit")
SHARED_GENERATION = ("temperature", "max_new_tokens")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def config_sha(cfg: dict) -> str:
    return sha(json.dumps(cfg, ensure_ascii=False, sort_keys=True).encode())


# ---------- Input files ----------
class BadRun(Exception):
    """The archive or folder is not suitable; the text explains why."""


class RunFiles:
    """A run of the training notebook: a zip archive from Colab or an unpacked folder. Files may be compressed to .gz."""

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
        """A file from the folder with answers; in an archive train_meta.json is one level higher."""
        folder = self.folders[0]
        for full in (str(d / (name + end)) for d in (folder, folder.parent) for end in ("", ".gz")):
            if full in self.names:
                if self.is_zip:
                    with zipfile.ZipFile(self.path) as z:
                        data = z.read(full)
                else:
                    data = (self.path / full).read_bytes()
                return gzip.decompress(data) if full.endswith(".gz") else data
        raise BadRun(f"file not found: {name}")


def check_run(files: RunFiles, cfg: dict) -> tuple[str, dict]:
    """Which run it is (M0, M1, G0, G1) and its description with hashes. The content of the answers is not parsed here."""
    if len(files.folders) != 1:
        raise BadRun(f"expected one folder with answers, found {len(files.folders)}: {list(map(str, files.folders))}")
    raw = {n: files.read(n) for n in ("config.json", "train_meta.json")}
    run, trained = json.loads(raw["config.json"]), json.loads(raw["train_meta.json"])["identity"]
    role = next((r for r, x in cfg["runs"].items() if all(run.get(k) == x[k] for k in ("model_key", "seed"))), None)
    if role is None:
        raise BadRun(f"model {run.get('model_key')!r} with training seed {run.get('seed')!r} is not part of experiment 04")
    need = {**cfg["run_requirements"], **cfg["runs"][role]}
    wrong = [f"{k} = {run.get(k)!r}, expected {v!r}" for k, v in need.items() if run.get(k) != v]
    wrong += [f"{k} = {trained[k]!r} in the trained adapter, expected {v!r}" for k, v in need.items()
              if k in trained and trained[k] != v]
    if not isinstance(run.get("gen_seed"), int):
        wrong.append("config.json has no gen_seed")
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
            wrong.append(f"{s}: {lines} answers, expected {expected} ({cfg['n_sentences'][s]} sentences with {need['n_samples']})")
    if wrong:
        raise BadRun(f"this is {role}, but " + "; ".join(wrong))
    return role, {"model_key": run["model_key"], "seed": run["seed"], "n_samples": run["n_samples"],
                  "gen_seed": run["gen_seed"], "sha256": {n: sha(b) for n, b in raw.items()}}


def check_same_recipe(found: dict[str, RunFiles], cfg: dict) -> None:
    """Two seeds of one model differ only in the seed; Mistral and Gemma were trained and sampled with the same recipe."""
    trained = {r: json.loads(f.read("train_meta.json"))["identity"] for r, f in found.items()}
    generated = {r: json.loads(f.read("config.json")) for r, f in found.items()}
    errors = [f"{r}: {name} has no field {k}" for name, data, keys in
              (("train_meta.json", trained, SHARED_TRAIN), ("config.json", generated, SHARED_GENERATION))
              for r, x in data.items() for k in keys if k not in x]

    def compare(a, b, data, keys, what):
        errors.extend(f"{what}: {k} = {data[a].get(k)!r} for {a} and {data[b].get(k)!r} for {b}"
                      for k in keys if data[a].get(k) != data[b].get(k))
    first = {}  # first run of each model
    for r in found:
        a = first.setdefault(cfg["runs"][r]["model_key"], r)
        compare(a, r, trained, sorted((trained[a].keys() | trained[r].keys()) - {"seed"}), "training of two seeds of one model")
    a, *others = first.values()
    for b in others:
        compare(a, b, trained, SHARED_TRAIN, "training of different models")
    for r in found:
        compare(a, r, generated, SHARED_GENERATION, "generation")
    if errors:
        raise SystemExit("The runs were produced with different parameters and cannot be compared:\n" + "\n".join(f"  {e}" for e in errors))


def find_runs(runs_dir: Path, cfg: dict) -> tuple[dict[str, RunFiles], dict[str, dict]]:
    """All four runs from the folder. If one is missing, we stop: a reduced system is not computed."""
    if not runs_dir.is_dir():
        raise SystemExit(f"Folder with runs not found: {runs_dir}")
    found, info, rejected = {}, {}, []
    for path in sorted(p for p in runs_dir.iterdir() if p.is_dir() or p.suffix == ".zip"):
        try:
            files = RunFiles(path)
            if not files.folders:
                continue
            role, about = check_run(files, cfg)
        except (BadRun, zipfile.BadZipFile, zlib.error, OSError, EOFError, ValueError, KeyError) as e:
            rejected.append(f"{path.name}: {e if isinstance(e, BadRun) else f'cannot be read ({type(e).__name__}: {e})'}")
            continue
        if role in found and info[role] != about:
            raise SystemExit(f"Two different runs of {role}: {found[role].path.name} and {path.name}. Keep one")
        if role not in found:  # an archive and its unpacked copy are the same run
            found[role], info[role] = files, about
    missing = [r for r in cfg["runs"] if r not in found]
    if missing:
        text = [f"Runs found: {', '.join(sorted(found)) or 'none'}. All four are required, missing:"]
        text += [f"  {r}: {x['model_key']}, training seed {x['seed']}, {x['n_samples']} answers"
                 for r, x in cfg["runs"].items() if r in missing]
        if rejected:
            text += ["Rejected:", *(f"  {x}" for x in rejected)]
        raise SystemExit("\n".join(text))
    for x in rejected:
        print(f"Skipped: {x}")
    roles = list(cfg["runs"])
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            if info[a]["gen_seed"] == info[b]["gen_seed"]:
                raise SystemExit(f"{a} and {b} have the same gen_seed {info[a]['gen_seed']}: their answers are dependent")
            for s in SPLITS:
                name = f"parsed_answers_{s}.jsonl"
                if info[a]["sha256"][name] == info[b]["sha256"][name]:
                    raise SystemExit(f"{a} and {b} have identical answers on {s}: one run was copied in place of the other")
    check_same_recipe({r: found[r] for r in roles}, cfg)
    return {r: found[r] for r in roles}, {r: info[r] for r in roles}


def load_answers(files: RunFiles, split: str, n_samples: int, gold_records: list[dict]) -> list[dict[str, list[tuple]]]:
    """Answers by number 0…n-1: the order is given by the field sample, not by the order of lines in the file."""
    text = {r["ID"]: r["Text"].lower() for r in gold_records}
    rows: dict[tuple, list[tuple]] = {}
    for line in files.read(f"parsed_answers_{split}.jsonl").decode("utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        key, tuples = (row["id"], row["sample"]), [tuple(t) for t in row["tuples"]]
        if key in rows:
            raise SystemExit(f"{files.path.name}, {split}: answer {key} is repeated")
        bad = [t for t in tuples if any(x.lower() not in text.get(row["id"], "") for x in t[:-2])]
        if row["id"] in text and bad:
            raise SystemExit(f"{files.path.name}, {split}: an inexact quote was not removed: {row['id']}, {bad[0]}")
        rows[key] = tuples
    wanted = {(i, k) for i in text for k in range(n_samples)}
    if rows.keys() != wanted:
        raise SystemExit(f"{files.path.name}, {split}: missing answers {len(wanted - rows.keys())}, "
                         f"unexpected {len(rows.keys() - wanted)}")
    return [{i: rows[i, k] for i in text} for k in range(n_samples)]


# ---------- Systems ----------
def build_system(members: dict[str, int], answers: dict[str, list[dict]], ignore_case: bool = True) -> dict[str, list[tuple]]:
    """Voting of the first k answers of each model; the threshold is a strict majority, VA are clipped to [1, 9]."""
    pool = [a for model, k in members.items() for a in answers[model][:k]]
    if len(pool) != sum(members.values()):
        raise ValueError(f"Fewer answers than the system needs {members}")
    return vote_pool(pool, ignore_case)


def vote_pool(pool: list[dict], ignore_case: bool = True) -> dict[str, list[tuple]]:
    """Voting of a given set of answers; the threshold is a strict majority, VA are clipped to [1, 9]."""
    return clip_va({sid: vote([a[sid] for a in pool], len(pool) // 2 + 1, ignore_case=ignore_case) for sid in pool[0]})


def shift_passes(b: float, se: float, ratio: float) -> bool:
    return abs(b) > ratio * se


def loo_shifted(pred: dict, gold: dict) -> dict:
    """Shift where b for each review is estimated on the other reviews."""
    out = {}
    for r in dict.fromkeys(map(review_id, gold)):
        rest = {s: g for s, g in gold.items() if review_id(s) != r}
        b = estimate_arousal_shift({s: pred[s] for s in rest}, rest, 2, n_boot=100)["b"]  # the error is not needed here
        out.update(apply_arousal_shift({s: pred[s] for s in gold if review_id(s) == r}, b))
    return out


# ---------- Bootstrap ----------
def boot_cf1(counts: np.ndarray, w: np.ndarray) -> np.ndarray:
    """cF1 of a system on each bootstrap resample of reviews; w is the same for all systems, so differences are paired."""
    return 2 * (w @ counts[:, 0]) / np.maximum(w @ (counts[:, 1] + counts[:, 2]), 1)


def boot_cf1_shifted(pred: dict, gold: dict, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The same with a shift specific to each resample: b[i] is re-estimated on the i-th resample of dev."""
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
    """cF1 of systems in one state (without or with the shift): the exact value and the bootstrap resamples."""

    def __init__(self, point: dict[str, float], boot: dict[str, np.ndarray]):
        self.point, self.boot = point, boot

    def mean(self, names: list[str]) -> tuple[float, np.ndarray]:
        """Mean over systems; in the bootstrap we average within each resample."""
        return float(np.mean([self.point[n] for n in names])), np.mean([self.boot[n] for n in names], axis=0)

    def value(self, names: list[str]) -> dict:
        point, boot = self.mean(names)
        return {"cF1": point, **interval(boot)}


def difference(new: Scores, new_names: list[str], base: Scores, base_names: list[str]) -> dict:
    (p, x), (q, y) = new.mean(new_names), base.mean(base_names)
    return {"new": p, "base": q, "diff": p - q, **interval(x - y)}


def comparisons(cfg: dict, states: dict[str, tuple[Scores, Scores]]) -> list[dict]:
    """Mistral + Gemma against two Mistral, 30 and 15 answers of one Mistral: mean over the main pairs and each pair. Then two Mistral against one."""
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
    """Pairs matched with gold, separately for gold valence ≥ 5 and < 5: arousal error and VA quality before and after the shift."""
    def measure(pred, positive):
        pairs = [(p, q) for s, g in gold.items() for p, q in matched_pairs(pred[s], g) if (q[-2] >= 5) is positive]
        if not pairs:
            return 0, None
        return len(pairs), {"arousal_error": float(np.mean([p[-1] - q[-1] for p, q in pairs])),
                            "va_quality": float(np.mean([va_quality(p, q) for p, q in pairs]))}
    out = {}
    for name, positive in (("positive", True), ("negative", False)):
        (n, x), (_, y) = measure(before, positive), measure(after, positive)  # the shift does not change the set of pairs
        out[name] = {"n_pairs": n, "without_shift": x, "final": y}
    return out


# ---------- Diagnostics after test, not for selection ----------
NOISE_DRAWS = 200  # random draws of 15 out of 30 Mistral answers for each main pair
NOISE_SEED = 2028
ALT_SAMPLES = tuple(range(15, 30))  # the second 15 answers of Mistral


def polarity_worse(before: dict, after: dict, gold: dict) -> dict:
    """How many matched pairs lost VA quality after the shift, separately for gold valence ≥ 5 and < 5."""
    out = {name: {"n_pairs": 0, "n_worse": 0} for name in ("positive", "negative")}
    for s, g in gold.items():
        for (p, q), (p2, q2) in zip(matched_pairs(before[s], g), matched_pairs(after[s], g), strict=True):
            if q != q2 or p[:-2] != p2[:-2]:
                raise ValueError(f"{s}: the shift changed the set of matched pairs")
            x = out["positive" if q[-2] >= 5 else "negative"]
            x["n_pairs"] += 1
            x["n_worse"] += va_quality(p2, q) < va_quality(p, q) - 1e-12
    for x in out.values():
        x["share_worse"] = x["n_worse"] / x["n_pairs"] if x["n_pairs"] else None
    return out


def subset_system(mistral: list[dict], gemma: list[dict], samples, dev_gold: dict, test_gold: dict, cfg: dict) -> dict:
    """A pair of the Mistral answers numbered samples and the first 15 Gemma answers; b and the shift decision come from dev, as in the main rule.

    mistral and gemma: {"dev": answers, "test": answers} of one model.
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
                     draws: int | None = None, seed: int = NOISE_SEED) -> dict:
    """For each pair: random draws of 15 out of all Mistral answers, Gemma uses the first 15.

    answers[model] = {"dev": answers, "test": answers}. The draws are independent: each pair has its own generator.
    """
    draws = NOISE_DRAWS if draws is None else draws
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


# ---------- Decisions on dev ----------
def gemma_rejected(diffs: list[dict]) -> bool:
    """Gemma is rejected only if for each main pair the 95% interval of (Mistral + Gemma) − (two Mistral) lies entirely below zero."""
    return all(d["ci_high"] < 0 for d in diffs)


def decide(cfg: dict, preds: dict[str, dict], gold: dict) -> dict:
    """Everything that is selected: the constants, whether to apply them, whether to keep Gemma. Plus the scores on dev."""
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
    """Numbers with 8 decimals: the evaluator sums in set iteration order, so the last digits change between runs."""
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 8) if isinstance(x, float) else x


def same(a, b) -> bool:
    """Equality of decisions; numbers may differ by the precision of another machine."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if type(a) is float and type(b) is float:
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-7)
    return type(a) is type(b) and a == b


# ---------- Steps ----------
class Experiment:
    def __init__(self, cfg: dict, runs_dir: Path):
        self.cfg = cfg
        self.official = ROOT / cfg["official_repo"]
        commit = subprocess.run(["git", "-C", str(self.official), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if commit != cfg["official_commit"]:
            raise SystemExit(f"{self.official}: commit {commit or 'unknown'}, expected {cfg['official_commit']}")
        self.files, runs = find_runs(runs_dir, cfg)
        self.alt_preds: dict[str, dict] = {}
        self.inputs = {"config_sha256": config_sha(cfg), "official_commit": commit, "runs": runs}

    def load(self, split: str) -> tuple[list[dict], dict, dict]:
        """Gold records, gold as tuples and answers of the models on one split."""
        c = self.cfg
        records = load_gold(self.official / "task-dataset" / "track_a", c["subtask"], c["lang"], c["domain"], split)
        if len(records) != c["n_sentences"][split]:
            raise SystemExit(f"{split}: gold has {len(records)} sentences, expected {c['n_sentences'][split]}")
        answers = {m: load_answers(f, split, c["runs"][m]["n_samples"], records) for m, f in self.files.items()}
        return records, records_to_dict(records, c["subtask"]), answers

    def build(self, answers: dict, **kw) -> dict[str, dict]:
        return {name: build_system(members, answers, **kw) for name, members in self.cfg["systems"].items()}

    def official_score(self, pred: dict, records: list[dict], gold: dict) -> dict:
        t = self.cfg["subtask"]
        res = score(to_records(pred, t), records, t, self.official / "evaluation_script" / "metrics_subtask_1_2_3.py")
        if abs(res["cF1"] - fast_cf1(pred, gold)) > 1e-9:
            raise SystemExit("The fast cF1 differs from the official one")
        return res

    def dev(self) -> dict:
        records, gold, answers = self.load("dev")
        preds = self.build(answers)
        decisions = decide(self.cfg, preds, gold)
        for name, p in preds.items():  # check the fast cF1 against the official evaluator
            self.official_score(p, records, gold)
        return {"inputs": self.inputs, **decisions}

    def test(self, decisions: dict) -> tuple[dict, dict[str, dict]]:
        """Metrics and predictions. Decisions are taken from decisions; on dev they are only verified."""
        c = self.cfg
        if decisions.get("inputs") != self.inputs:
            raise SystemExit("decisions.json was computed from other input files or with another config.json:\n"
                             + "\n".join(changed(decisions.get("inputs", {}), self.inputs)))
        _, dev_gold, dev_answers = self.load("dev")
        dev_preds = self.build(dev_answers)
        if not same({k: v for k, v in decisions.items() if k != "inputs"}, decide(c, dev_preds, dev_gold)):
            raise SystemExit("decisions.json does not match the computation on the same dev answers: the file was edited by hand "
                             "or the code changed after the dev step")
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
                raise SystemExit(f"{n}: some dev resamples have no matched pairs, the error of b cannot be estimated")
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
        """After test, selects nothing: share of pairs with worse VA after the shift, second 15 answers of Mistral, generation noise."""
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
    return [] if old == new else [f"  {path.lstrip('/')}: was {old!r}, now {new!r}"]


# ---------- Report ----------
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
    return names[0] if len(names) == 1 else "mean of " + " and ".join(names)


def shift_cell(s: dict) -> str:
    return "yes" if s["apply"] else "no"


def shift_note(main: list[str], shifts: dict) -> str:
    """Empty if the shift is applied to the whole main system."""
    applied = [n for n in main if shifts[n]["apply"]]
    if applied == main:
        return ""
    return f"shift applied only to {', '.join(applied)}" if applied else "shift not applied by the rule"


def polarity_table(by_system: dict, shifts: dict) -> list[str]:
    def row(names, group):
        cells = [by_system[n][group] for n in names]
        counts = " and ".join(str(x["n_pairs"]) for x in cells)

        def mean(state, key, form):
            if state == "final" and not any(shifts[n]["apply"] for n in names):
                return "not applied"
            return form(np.mean([x[state][key] for x in cells])) if all(x["n_pairs"] for x in cells) else "—"
        return [title(names), {"positive": "≥ 5", "negative": "< 5"}[group], counts,
                *(mean(s, k, f) for k, f in (("arousal_error", "{:+.3f}".format), ("va_quality", pct)) for s in ("without_shift", "final"))]
    main = list(by_system)
    return table(["System", "Gold valence", "Matched pairs", "Arousal error before", "Arousal error after", "VA quality before", "VA quality after"],
                 [row(names, g) for names in ([main] if len(main) > 1 else []) + [[n] for n in main] for g in ("positive", "negative")])


def dev_tables(cfg: dict, d: dict) -> list[str]:
    """d is decisions.json or metrics.json: both contain the constants, the decision on Gemma and the dev scores."""
    dec = d.get("decisions", d)
    k, shifts = cfg["shift_min_se_ratio"], dec["arousal_shift"]
    L = table(["System", "Votes", "Threshold", "cF1 without shift [95%]", "cF1 with shift*", "Gain from the shift* [95%]", "b", "SE", "Pairs",
               f"abs(b) > {k} SE"],
              [[n, v := sum(cfg["systems"][n].values()), v // 2 + 1, val(r["without_shift"]),
                pct(r["shift_leave_one_review_out"]["cF1"]), dif(r["shift_gain"]), f"{shifts[n]['b']:+.3f}",
                f"{shifts[n]['se']:.3f}", shifts[n]["n_pairs"], shift_cell(shifts[n])] for n, r in d["dev"]["systems"].items()])
    L += ["\\* `b` for each review is estimated on the other reviews; test uses `b` from the whole dev set.", ""]
    L += table(["Pair", f"Pair − {cfg['two_mistral']}, dev, without shift [95%]", "Interval entirely below zero"],
               [[p, dif(r), "yes" if r["ci_high"] < 0 else "no"] for p, r in dec["gemma"]["mix_minus_two_mistral"].items()])
    L += [f"Gemma is {'dropped, the main system is ' + cfg['two_mistral'] if dec['gemma']['rejected'] else 'kept'}: "
          "it is dropped only if the interval is below zero for both pairs.", ""]
    return L


def build_report(m: dict) -> str:
    c, t, dec = m["config"], m["test"], m["decisions"]
    main, shifts = dec["main_systems"], dec["arousal_shift"]
    note = shift_note(main, shifts)
    L = ["# 04. Mistral + Gemma ensemble, ST2: result tables", "",
         "Generated by `run.py test`. Decisions on dev: `decisions.json`; all numbers: `metrics.json`.",
         f"cF1 × 100, official evaluator. 95% intervals: paired bootstrap over reviews, {c['n_boot']} resamples; with the shift they include the "
         "error of `b`, but not the variation between training runs. M0, M1: Mistral-24B with training seeds 0 and 1; G0, G1: Gemma-27B. "
         "`M0` has 15 answers, `M0x30` has 30, `M0+G0` has 15 of each model.", "", "## Main result, test", ""]
    L += table(["System", "cF1"],
               [[f"**Main system, {note or 'with arousal shift'}: {title(main)}**", f"**{val(t['main']['final'])}**"],
                [f"Same system without shift: {title(main)}", val(t["main"]["without_shift"])],
                *([source, f"{x:.2f}"] for source, x in c["references_percent"].items())])
    L += ["## All systems, test", ""]
    L += table(["System", "Votes", "Without shift [95%]", "With shift [95%]", "b (dev)", "cPrec", "cRec", "Tuples", "Case-sensitive, without shift"],
               [[n, sum(c["systems"][n].values()), val(r["without_shift"]),
                 val(r["final"]) if shifts[n]["apply"] else "not applied",
                 f"{shifts[n]['b']:+.3f}", pct(r["final"]["cPrecision"]), pct(r["final"]["cRecall"]), r["n_pred"],
                 pct(r["case_sensitive_without_shift_cF1"])] for n, r in t["systems"].items()])
    L += ["cPrec and cRec refer to the final state (with the shift where it is applied).", "",
          "## Comparisons, test", "", "Difference in cF1 points. An interval that includes zero does not show an improvement.", ""]
    kinds = {"two_mistral": "two Mistral, 15 answers each", "mistral_30": "one Mistral, 30 answers", "mistral_15": "one Mistral, 15 answers"}
    L += table(["System", "Baseline", "Both without shift", "Both with shift", "First with shift, second without"],
               [[title(r["new"]), f"{kinds[r['kind']]}: {title(r['base'])}", dif(r["without_shift"]), dif(r["final"]),
                 dif(r["final_vs_base_without_shift"])] for r in t["comparisons"]])
    L += ["## Effect of the arousal shift, test", ""]

    def fixed(g):
        return f"[{100 * g['fixed_b']['ci_low']:+.2f}; {100 * g['fixed_b']['ci_high']:+.2f}]"
    applied = any(shifts[n]["apply"] for n in main)
    rows = [[f"**main: {title(main)}**" + (f", {note}" if note and applied else ""), t["main"]["shift_gain"] if applied else None]]
    L += table(["System", "Before", "After", "Gain [95%, with the error of b]", "95% with fixed b"],
               [[n, pct(g["base"]), pct(g["new"]), dif(g), fixed(g)] if g else [n, "—", "—", "not applied", "—"]
                for n, g in rows + [[n, r["shift_gain"]] for n, r in t["systems"].items()]])
    L += ["### By gold polarity (diagnostic)", "",
          "Pairs matched with gold. Arousal error: mean of prediction − gold; VA quality: mean of 1 − distance / √128, in percent.", ""]
    L += polarity_table({n: t["main_by_gold_polarity"][n] for n in main}, shifts)
    L += diagnostics_lines(c, m["post_test_diagnostics"])
    return "\n".join(L + ["## Dev: constants and decisions", "", *dev_tables(c, m)])


def diagnostics_lines(c: dict, d: dict) -> list[str]:
    alt, noise, sd4 = d["mistral_samples_15_29"], d["generation_noise"], d["four_pairs_sd"]
    mm = alt["mean_of_pairs"]
    L = ["## Sampling noise (diagnostic, not used for selection)", "",
         f"Mistral answers {alt['samples'][0]}–{alt['samples'][-1]} instead of 0–14, the same 15 Gemma answers, `b` re-estimated on dev:", ""]
    L += table(["System", "b (dev)", "Without shift", "With shift", "− main, without shift", "− main, with shift"],
               [[f"{x['name']} (instead of {p})", f"{x['b']:+.3f}", pct(x["without_shift"]), pct(x["final"]),
                 f"{100 * x['minus_main']['without_shift']:+.2f}", f"{100 * x['minus_main']['final']:+.2f}"] for p, x in alt["pairs"].items()]
               + [["mean", "", pct(mm["without_shift"]), pct(mm["final"]),
                   f"{100 * mm['minus_main']['without_shift']:+.2f}", f"{100 * mm['minus_main']['final']:+.2f}"]])

    def cell(x):
        return f"{pct(x['mean'])} ± {100 * x['sd']:.2f} [{pct(x['p2_5'])}; {pct(x['p97_5'])}]"
    L += [f"{noise['draws']} random draws of 15 out of 30 Mistral answers per pair; mean ± SD [2.5th; 97.5th percentile]. The draws overlap and "
          "Gemma sampling is not varied, so the SD is a lower bound:", ""]
    L += table(["System", "Without shift", "With shift"],
               [[p, cell(x["summary"]["without_shift"]), cell(x["summary"]["final"])] for p, x in noise["pairs"].items()]
               + [["mean of the two pairs", cell(noise["mean_of_pairs"]["without_shift"]), cell(noise["mean_of_pairs"]["final"])]])
    L += [f"For comparison, the SD over the four Mistral + Gemma pairs (different training seeds) is {100 * sd4['without_shift']:.2f} "
          f"without and {100 * sd4['final']:.2f} with the shift.", ""]
    return L


# ---------- Entry point ----------
def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=SPLITS)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--runs", type=Path, help="folder with run archives or run folders, default: runs_dir from config.json")
    parser.add_argument("--out", type=Path, default=HERE, help="where to write the results")
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    path = args.out / "decisions.json"
    if args.step == "test" and not path.is_file():
        raise SystemExit(f"{path} not found: run `run.py dev` first. Test is not scored without decisions made on dev")
    exp = Experiment(cfg, args.runs or ROOT / cfg["runs_dir"])
    if args.step == "dev":
        text = dump(exp.dev())
        if path.is_file() and not same(json.loads(path.read_text(encoding="utf-8")), json.loads(text)):
            raise SystemExit(f"{path} exists and differs from the new computation, not overwriting it. If the inputs were changed on purpose, "
                             "delete the file and repeat")
        args.out.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            path.write_text(text, encoding="utf-8")
        print("\n".join(dev_tables(cfg, json.loads(text))))
        print(f"Decisions: {path}")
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
