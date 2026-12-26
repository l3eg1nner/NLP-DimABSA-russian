"""Experiment 08: quote boundaries in voting. Uses train and dev only, test is not read. No GPU needed.

Prints four sections: annotation of train and dev, boundary variants among the answers, scores of the rules, changes line by line.
"""
from __future__ import annotations

import importlib.util
import re
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("exp06_for_08", ROOT / "experiments/06_mistral_gemma_joint_ensemble_st2_st3/run.py")
e6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e6)  # this also adds src to sys.path; no data are read on import

from dimabsa.bootstrap import bootstrap_diff_counts, review_counts  # noqa: E402
from dimabsa.data import load_gold, read_jsonl, records_to_dict, review_id  # noqa: E402
from dimabsa.evaluate import clip_va, fast_cf1, score, to_records  # noqa: E402

TRACK = ROOT.parent / "external/DimABSA2026/task-dataset/track_a"
SCRIPT = ROOT.parent / "external/DimABSA2026/evaluation_script/metrics_subtask_1_2_3.py"
N_ANSWERS, ALPHAS = 15, (0.2, 0.3, 0.4, 0.5)
MODELS = {f"{m}{s}{x}": ROOT / f"experiments/{folder}/runs/{name}_rus-restaurant_st{t}_train_only_seed{s}"
          for x, t, folder in (("", 2, "03_mistral_gemma_train_only_st2"), ("t", 3, "05_mistral_gemma_ensemble_st3"))
          for m, name in (("M", "mistral-small-3.2-24b"), ("G", "gemma-3-27b")) for s in (0, 1)}
PAIRS = (("M0", "G0"), ("M1", "G1"), ("M0", "G1"), ("M1", "G0"))
SYSTEMS = {  # name → subtask and models
    2: {"eight": list(MODELS), **{"+".join(p): list(p) for p in PAIRS}, "M0": ["M0"], "M1": ["M1"]},
    3: {"eight": list(MODELS), **{"+".join(x + "t" for x in p): [x + "t" for x in p] for p in PAIRS}, "M0t": ["M0t"], "M1t": ["M1t"]},
}
RULES = {"plain": (False, None), "A": (True, None)} | {f"B {a}": (False, a) for a in ALPHAS} | {f"A+B {a}": (True, a) for a in ALPHAS}

@lru_cache(None)
def words(s: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", s.lower()))


def load_answers(folder: Path) -> list[dict[str, list[tuple]]]:
    path, = folder.rglob("parsed_answers_dev.jsonl*")
    out = [{} for _ in range(N_ANSWERS)]
    for r in read_jsonl(path):
        if r["sample"] < N_ANSWERS:
            out[r["sample"]][r["id"]] = [tuple(t) for t in r["tuples"]]
    return out


# ---------- Rules ----------
@lru_cache(None)
def nested(x: str, y: str) -> bool:
    """One quote is entirely contained in the other as consecutive words."""
    a, b = sorted((words(x), words(y)), key=len)
    return any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))


def related(p: tuple, q: tuple) -> bool:
    return nested(p[0], q[0]) and nested(p[1], q[1])


def length(p: tuple) -> int:
    return len(words(p[0])) + len(words(p[1]))


def collect(pool: list[dict], sid: str) -> dict[tuple, dict[int, tuple]]:
    """Pair → {answer number: tuple}; ordered by first occurrence."""
    votes: dict[tuple, dict] = {}
    for i, answer in enumerate(pool):
        for t in answer[sid]:
            votes.setdefault(e6.pair(t), {}).setdefault(i, t)
    return votes


def make_groups(votes: dict, threshold: int) -> list[tuple]:
    """[(centre, variants with the centre first, votes of the group)].

    The centre is the most voted pair not used yet; a variant is compared only with the centre, so there are no chains.
    A pair with a majority of its own is a separate mention and does not join another group
    (two such pairs occur together in at least one answer).
    """
    order = sorted(votes, key=lambda p: -len(votes[p]))
    used, out = set(), []
    for c in order:
        if c in used:
            continue
        group = [c] + [p for p in order if p not in used and p != c and len(votes[p]) < threshold and related(p, c)]
        used.update(group)
        out.append((c, group, len(set().union(*(votes[p] for p in group)))))
    return out


def apply_rule(pool: list[dict], union: bool, alpha: float | None) -> dict[str, list[tuple]]:
    """union — is rule A, alpha is the threshold of rule B. VA is the mean over the votes of the chosen pair."""
    threshold, out = len(pool) // 2 + 1, {}
    for sid in pool[0]:
        votes = collect(pool, sid)
        out[sid] = []
        for c, group, n in make_groups(votes, threshold):
            if (n if union else len(votes[c])) < threshold:
                continue
            best = c
            if alpha is not None:
                ok = [p for p in group if len(votes[p]) >= alpha * n or p == c]
                best = min(ok, key=lambda p: (-length(p), -len(votes[p])))
            ts = list(votes[best].values())
            out[sid].append((ts[0][0], ts[0][-3], mean(t[-2] for t in ts), mean(t[-1] for t in ts)))
    return clip_va(out)


LEFT = re.compile(r"\b((?:всегда|в целом|будем|буду|так(?:ой|ая|ое|ие|ого|их|ую|им|ими|ом))\s+)$", re.I)


def extend_left(pred: dict[str, list[tuple]], text: dict[str, str]) -> dict[str, list[tuple]]:
    """Rule C: a word from LEFT right before the opinion becomes part of the quote. The word list was compiled from the errors on dev."""
    def one(sid, t):
        m = LEFT.search(text[sid][:max(text[sid].lower().find(t[1].lower()), 0)])
        return (t[0], m[1] + t[1], *t[2:]) if m else t
    return {sid: [one(sid, t) for t in ts] for sid, ts in pred.items()}


def as_pairs(models: list[str], answers: dict) -> list[dict]:
    return [a for m in models for a in answers[m, "pairs"]]


def with_category(pred: dict, models: list[str], answers: dict) -> dict:
    """Category from the ST3 answers for the pair itself, as in 06; if there are none, from the ST3 answers for its variants."""
    st3 = [a for m in models if m.endswith("t") for a in answers[m]]
    out = {}
    for sid, ts in pred.items():
        out[sid] = []
        for t in ts:
            p = e6.pair(t)
            voters = [{sid: [q for q in a[sid] if e6.pair(q) == p]} for a in st3]
            if not any(a[sid] for a in voters):
                voters = [{sid: [(t[0], q[1], *t[1:]) for q in a[sid] if related(e6.pair(q), p)]} for a in st3]
            out[sid] += e6.add_category({sid: [t]}, voters)[sid]
    return out


# ---------- 1. Annotation ----------
DEGREE = set("очень весьма достаточно довольно вполне слишком крайне безумно чуть немного абсолютно совсем не нет ни самый самая самое самые".split())
FRAME = r"всегда|в целом|буд(?:у|ем)|так(?:ой|ая|ое|ие|ого|их|ую)|тоже|также|действительно|просто|вообще"


def section_annotation(train: list[dict], dev: list[dict]) -> None:
    print("\n=== 1. Annotation of train and dev ===")

    def stats(records):
        qs = [q for r in records for q in r.get("Triplet", r.get("Quadruplet"))]
        o, a = [words(q["Opinion"]) for q in qs], [words(q["Aspect"]) for q in qs]
        bare = [tuple(w for w in x if w not in DEGREE) or x for x in o]
        def share(z): return 100 * mean(len(x) > 1 for x in z)
        def avg(z): return mean(map(len, z))
        return {"multi-word opinions, %": share(o), "words per opinion": avg(o), "start with «очень», %": 100 * mean(x[0] == "очень" for x in o),
                "multi-word without intensifiers and «не», %": share(bare), "words without intensifiers and «не»": avg(bare),
                "multi-word aspects, %": share(a), "words per aspect": avg(a),
                "words per sentence": mean(len(words(r["Text"])) for r in records), "pairs per sentence": len(qs) / len(records)}
    s, d = stats(train), stats(dev)
    by_review: dict[str, list] = {}
    for r in train:
        by_review.setdefault(review_id(r["ID"]), []).append(r)
    sizes = [len(x) for x in by_review.values()]
    rng = np.random.default_rng(2026)
    draws = [stats([train[i] for i in rng.integers(len(train), size=len(dev))]) for _ in range(2000)]
    print(f"reviews in train {len(sizes)}, dev {len({review_id(r['ID']) for r in dev})}, shared {len(by_review.keys() & {review_id(r['ID']) for r in dev})}")
    print("quantity | train | dev | share of random samples of 48 train sentences with a value not below dev")
    for k in s:
        print(f"{k} | {s[k]:.2f} | {d[k]:.2f} | {mean(x[k] >= d[k] for x in draws):.3f}")
    for name, records in (("train", train), ("dev", dev)):
        count: dict[str, list[int]] = {}
        for r in records:
            for o in {q["Opinion"].lower() for q in r.get("Triplet", r.get("Quadruplet"))}:
                text, start = r["Text"].lower(), r["Text"].lower().find(o)
                inside = re.match(rf"({FRAME}|очень)\s+\w", o)
                before = re.search(rf"\b({FRAME}|очень)\s+$", text[:start])
                m = inside or before
                if m:
                    word = re.sub(r"^так.*", "такой*", m[1]) if m[1] != "также" else "также"
                    count.setdefault(word, [0, 0])[0 if inside else 1] += 1
        print(f"{name}: word before the opinion [included, not included]:", dict(sorted(count.items())))


# ---------- 2. Variants ----------
def section_variants(pool: list[dict], gold: dict) -> dict[str, list]:
    print("\n=== 2. Boundary variants among 120 answers, ST2 ===")
    threshold, base = len(pool) // 2 + 1, apply_rule(pool, False, None)
    boundary, split, rest, hits = [], [], [], []
    direction = {"exact": 0, "shorter than gold": 0, "longer than gold": 0}
    for sid, g in gold.items():
        votes = collect(pool, sid)
        chosen = {e6.pair(t) for t in base[sid]}
        golds = {e6.pair(t) for t in g}
        for q in sorted(golds):
            direction["exact"] += len(votes.get(q, ()))
            for p in votes.keys() - golds:
                if related(p, q):
                    direction["shorter than gold" if length(p) < length(q) else "longer than gold"] += len(votes[p])
            own = len(votes.get(q, ()))
            var = sorted((p for p in votes if p != q and related(p, q)), key=lambda p: -len(votes[p]))
            union = len(set().union(*(votes[p] for p in votes if p == q or related(p, q)), set()))
            if q in chosen:
                longer = [p for p in var if length(p) > length(q) and p not in chosen]
                hits.append((q, own, union, max(((len(votes[p]), p) for p in longer), default=(0, None)), var))
                continue
            taken = [p for p in var if p in chosen and p not in golds]
            if taken:
                boundary.append((q, own, taken[0], len(votes[taken[0]]), union))
            elif union >= threshold and not any(p in chosen for p in var):
                split.append((q, own, union, [(p, len(votes[p])) for p in var[:4]]))
            else:
                near = sorted(((len(v), p) for p, v in votes.items() if words(p[0]) == words(q[0]) or nested(p[1], q[1])), reverse=True)[:2]
                rest.append((q, own, union, near))
    print(f"gold pairs {sum(map(len, gold.values()))}, found {len(hits)}, boundary {len(boundary)}, split {len(split)}, other {len(rest)}")
    print("Votes for pairs nested with gold:", direction)
    print("Boundary errors: gold (votes) ← chosen (votes), together")
    for q, own, p, n, u in boundary:
        print(f"  {q} ({own}) ← {p} ({n}), {u}")
    print("Split votes: no variant passed, together they reach the majority")
    for x in split:
        print("  ", x)
    print("Other misses: gold, votes, together with nested ones, similar pairs")
    for x in sorted(rest, key=lambda x: -x[2]):
        print("  ", x)
    shares = [(n / u, n, q, p) for q, own, u, (n, p), _ in hits if n]
    print(f"Correct pairs: {len(hits)}; {len(shares)} have a longer variant; "
          + ", ".join(f"share ≥{a}: {sum(s >= a for s, *_ in shares)}" for a in ALPHAS))
    for s, n, q, p in sorted(shares, key=lambda x: -x[0])[:15]:
        print(f"   {s:.2f} ({n}) {q} → {p}")
    print("   with a shorter variant:", sum(any(length(p) < length(q) for p in v) for q, *_, v in hits))
    # Calibration: accepted pairs whose correct mention is known (correct and boundary ones), by the share of the longer variant.
    for lo, hi in ((0.05, .2), (.2, .3), (.3, .4), (.4, .5)):
        good = sum(lo <= s < hi for s, *_ in shares)
        bad = sum(lo <= own / u < hi for _, own, _, _, u in boundary)
        print(f"   share of the longer variant {lo}–{hi}: gold is the longer one in {bad} of {good + bad}")
    return {"hits": hits, "boundary": boundary, "split": split, "rest": rest}


# ---------- 3. Scores ----------
def evaluate(preds: dict[str, dict], gold: dict, records: list[dict], t: int, official: bool) -> dict:
    out = {}
    for n, p in preds.items():
        shifted = e6.e5.loo_shifted(p, gold, t)
        q = e6.pair_quality(p, gold)
        for x in (p, shifted) if official and n in ("plain", "A", "A+B, α held out") else ():  # one call takes about 9 s
            if abs(score(to_records(x, t), records, t, SCRIPT)["cF1"] - fast_cf1(x, gold)) > 1e-9:
                raise SystemExit("the fast cF1 differs from the official one")
        out[n] = {**q, "cF1": fast_cf1(p, gold), "shifted": shifted, "cF1s": fast_cf1(shifted, gold)}
    return out


def select_without_own_review(names: list[str], preds: dict, gold: dict) -> tuple[dict, dict]:
    """For each review, the rule with the best cF1 (without shift) on the others; ties go to the first in names."""
    counts = {n: review_counts(preds[n], gold) for n in names}
    reviews = list(dict.fromkeys(map(review_id, gold)))
    out, chosen = {}, {}
    for i, r in enumerate(reviews):
        def cf1(n):
            s = np.delete(counts[n], i, axis=0).sum(axis=0)
            return 2 * s[0] / (s[1] + s[2])
        best = max(names, key=lambda n: round(cf1(n), 12))
        chosen[best] = chosen.get(best, 0) + 1
        out |= {sid: preds[best][sid] for sid in gold if review_id(sid) == r}
    return out, chosen


def section_rules(answers: dict, gold: dict, records: dict) -> dict:
    """Prints the tables and returns {(subtask, system): {rule: scores}}; gain is the improvement with the shift and its interval."""
    results = {}
    print("\n=== 3. Rules on dev ===")
    print("Gain over plain voting, points: cF1 without and with the arousal shift (b estimated without the review), 95% bootstrap over reviews")
    for t, systems in SYSTEMS.items():
        for name, models in systems.items():
            pool = as_pairs(models, answers)
            preds = {r: apply_rule(pool, *x) for r, x in RULES.items()}
            plain = preds["plain"]
            preds["C"] = extend_left(plain, {r["ID"]: r["Text"] for r in records[t]})
            if t == 3:
                if any(len(p) != len(q) for p, q in zip(plain.values(), preds["C"].values())):
                    raise SystemExit("C must not change the number of pairs")
                cat = with_category(plain, models, answers)
                c = {sid: [(q[0], x[1], *q[1:]) for x, q in zip(cat[sid], preds["C"][sid])] for sid in cat}
                preds = {r: with_category(p, models, answers) for r, p in preds.items() if r != "C"} | {"C": c}
            if name == "eight":  # plain voting must equal the system of 06
                split = {k: {m: answers[m] for m in models if m.endswith("t") == (k == 3)} for k in (2, 3)}
                same = e6.build_system(t, models, split, "pair")
                assert all(sorted(map(str, same[s])) == sorted(map(str, preds["plain"][s])) for s in same)
            for label, options in (("B, α held out", "B "), ("A+B, α held out", "A+B ")):
                names = [r for r in RULES if r.startswith(options)][::-1]  # ties go to the larger α
                preds[label], chosen = select_without_own_review(names, preds, gold[t])
                if name == "eight":
                    print(f"   [ST{t} {name}] {label}: chosen {chosen}")
            res = evaluate(preds, gold[t], records[t], t, official=name == "eight")
            base, results[t, name] = res["plain"], res
            print(f"\nST{t}, {name} ({len(pool)} votes)")
            for r, x in res.items():
                line = (f"  {r:18s} pairs {x['matched']}/{x['predicted']}/{x['gold']} F1 {100 * x['F1']:.1f}  cF1 {100 * x['cF1']:.2f}"
                        f"  with shift {100 * x['cF1s']:.2f}")
                if r != "plain":
                    d0, d1 = (bootstrap_diff_counts(review_counts(a, gold[t]), review_counts(b, gold[t]))
                              for a, b in ((preds["plain"], preds[r]), (base["shifted"], x["shifted"])))
                    x["gain"] = d1
                    line += "  | " + "; ".join(f"{100 * d['diff']:+.2f} [{100 * d['ci_low']:+.2f}; {100 * d['ci_high']:+.2f}]" for d in (d0, d1))
                print(line)
            # How many are correct among the same number of most voted pairs as A returns: comparison of A with a lower threshold.
            ranked = sorted(((len(v), p in {e6.pair(x) for x in g}) for sid, g in gold[t].items()
                             for p, v in collect(pool, sid).items()), key=lambda x: -x[0])[:res["A"]["predicted"]]
            print(f"  for reference: {len(ranked)} pairs with the most votes, without groups: {sum(x[1] for x in ranked)} correct, "
                  f"the last one has {ranked[-1][0]} votes")
            if name == "eight":
                changes(preds, gold[t], collect_all(pool))
    return results


def collect_all(pool: list[dict]) -> dict:
    return {sid: {p: len(v) for p, v in collect(pool, sid).items()} for sid in pool[0]}


def changes(preds: dict, gold: dict, votes: dict) -> None:
    print("  Changes against plain voting (+ became correct, − became wrong, · correctness unchanged):")
    for r in preds:
        if r == "plain" or "held out" in r:
            continue
        print(f"   {r}")
        for sid, g in gold.items():
            golds = {e6.pair(x) for x in g}
            old, new = ({e6.pair(x) for x in preds[n][sid]} for n in ("plain", r))
            for p in sorted(new - old):
                src = [o for o in sorted(old - new) if related(o, p)]
                was, now = any(o in golds for o in src), p in golds
                mark = "+" if now and not was else "−" if was and not now or not src and not now else "·"
                print(f"     {mark} {sid} {[(o, votes[sid][o]) for o in src] or 'new'} → {p} {votes[sid].get(p, 0)}")
            for o in sorted(old - new):
                if not any(related(o, p) for p in new - old):
                    print(f"     {'−' if o in golds else '+'} {sid} removed {o}")


def load_dev() -> tuple[list[dict], dict, dict, dict]:
    """train, dev records, dev gold and model answers on dev."""
    train = load_gold(TRACK, 2, "rus", "restaurant", "train")
    records = {t: load_gold(TRACK, t, "rus", "restaurant", "dev") for t in (2, 3)}
    gold = {t: records_to_dict(r, t) for t, r in records.items()}
    answers: dict = {m: load_answers(f) for m, f in MODELS.items()}
    answers |= {(m, "pairs"): [e6.st3_as_pairs(a) if m.endswith("t") else a for a in answers[m]] for m in MODELS}
    return train, records, gold, answers


def main() -> None:
    train, records, gold, answers = load_dev()
    section_annotation(train, records[2])
    section_variants(as_pairs(list(MODELS), answers), gold[2])
    section_rules(answers, gold, records)


if __name__ == "__main__":
    main()
