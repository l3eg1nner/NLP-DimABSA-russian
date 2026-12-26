import math
import random

import numpy as np
import pytest

from dimabsa.bootstrap import bootstrap_diff_counts, paired_bootstrap, review_counts
from dimabsa.data import gold_to_tuples, load_gold, records_to_dict
from dimabsa.evaluate import clip_va, fast_cf1, score, to_records
from dimabsa.shift import apply_arousal_shift, bootstrap_arousal_shift, estimate_arousal_shift
from dimabsa.voting import vote


# --- data and evaluator ---

@pytest.mark.parametrize("subtask", [2, 3])
def test_gold_against_gold(official, subtask):
    gold = load_gold(official["track_a"], subtask, "rus", "restaurant", "dev")
    preds = records_to_dict(gold, subtask)
    assert len(gold) == 48 and sum(map(len, preds.values())) == 102
    assert score(to_records(preds, subtask), gold, subtask, official["script"])["cF1"] == pytest.approx(1.0)
    assert fast_cf1(preds, preds) == pytest.approx(1.0)


def test_train_outlier_and_known_score(official):
    gold = load_gold(official["track_a"], 2, "rus", "restaurant", "train")
    assert len(gold) == 1239 and all(r["ID"] != "24713:3_998" for r in gold)
    preds = records_to_dict(gold, 2)
    # 0.9976, not 1: train contains repeated triplets.
    official_f1 = score(to_records(preds, 2), gold, 2, official["script"])["cF1"]
    assert official_f1 == pytest.approx(0.9976, abs=5e-5)
    assert fast_cf1(preds, preds) == pytest.approx(official_f1, abs=1e-12)


def test_gold_to_tuples_order():
    rec = {"ID": "1:1_0", "Quadruplet": [{"Aspect": "a", "Opinion": "o", "Category": "c", "VA": "7#6.5"}]}
    assert gold_to_tuples(rec, 3) == [("a", "c", "o", 7.0, 6.5)]
    assert gold_to_tuples(rec, 2) == [("a", "o", 7.0, 6.5)]
    assert to_records({"1:1_0": [("a", "c", "o", 7.0, 6.456)]}, 3) == [
        {"ID": "1:1_0", "Quadruplet": [{"Aspect": "a", "Category": "c", "Opinion": "o", "VA": "7.00#6.46"}]}]


@pytest.mark.parametrize("subtask", [2, 3])
def test_fast_cf1_matches_official(official, subtask):
    """Corrupted gold: omissions, extra tuples, repeats, other letter case, VA out of range."""
    gold = load_gold(official["track_a"], subtask, "rus", "restaurant", "dev")
    gold_t = records_to_dict(gold, subtask)
    for seed in range(5):
        rng = random.Random(seed)
        preds = {}
        for sid, ts in gold_t.items():
            if rng.random() < 0.1:
                continue  # the sentence is missing from the predictions
            out = []
            for t in ts:
                r = rng.random()
                va = (t[-2] + rng.gauss(0, 1), t[-1] + rng.gauss(0.5, 1.5))
                if r < 0.15:
                    continue
                key = t[:-2]
                if r < 0.3:
                    key = (key[0] + " x",) + key[1:]
                elif r < 0.45:
                    key = (key[0].upper(),) + key[1:]
                out.append(key + va)
                if r > 0.9:
                    out.append(key + va)
            preds[sid] = out
        official_f1 = score(to_records(preds, subtask), gold, subtask, official["script"])["cF1"]
        assert 0 < official_f1 < 1
        assert fast_cf1(preds, gold_t) == pytest.approx(official_f1, abs=1e-12)


def test_score_reports_failure(official):
    with pytest.raises(RuntimeError):
        score([], [{"ID": "1:1_0", "Triplet": []}], 2, official["script"])


@pytest.mark.parametrize("bad", [{"Aspect": None}, {"VA": "7.00"}])
def test_score_rejects_silently_skipped_records(official, bad):
    """The script skips a corrupted record and still prints cF1."""
    item = {"Aspect": "a", "Opinion": "o", "VA": "7.00#6.00"}
    gold = [{"ID": f"{i}:1_0", "Triplet": [item]} for i in range(2)]
    assert score(gold, gold, 2, official["script"])["cF1"] == pytest.approx(1.0)
    pred = [gold[0], {"ID": "1:1_0", "Triplet": [{**item, **bad}]}]
    with pytest.raises(RuntimeError):
        score(pred, gold, 2, official["script"])


@pytest.mark.parametrize("message", [
    "An unknown error occurred while processing line 1: x", "JSON parsing error at line 1: x",
    "Warning: Failed to parse VA values for ID '1'. Error: x"])
def test_score_checks_script_messages(tmp_path, message):
    script = tmp_path / "fake.py"
    script.write_text("print(\"Final Results: {'cF1': 1.0}\")", encoding="utf-8")
    assert score([], [], 2, script) == {"cF1": 1.0}
    script.write_text(f"print({message!r})\nprint(\"Final Results: {{'cF1': 1.0}}\")", encoding="utf-8")
    with pytest.raises(RuntimeError):
        score([], [], 2, script)


@pytest.mark.parametrize("bad", [
    (None, "o", 5.0, 5.0), ("a", 3, 5.0, 5.0), ("a", "o", math.nan, 5.0), ("a", "o", 5.0, math.inf),
    ("a", "o", 5.0, None), ("a", "o", np.float64("nan"), 5.0)])
def test_to_records_rejects_bad_fields(bad):
    with pytest.raises(ValueError):
        to_records({"1:1_0": [bad]}, 2)


def test_clip_va():
    preds = {"1:1_0": [("a", "o", 0.5, 9.7), ("b", "o", 9.2, 0.0), ("c", "o", 5.0, 6.0)], "1:2_1": []}
    assert clip_va(preds) == {"1:1_0": [("a", "o", 1.0, 9.0), ("b", "o", 9.0, 1.0), ("c", "o", 5.0, 6.0)], "1:2_1": []}
    assert preds["1:1_0"][0] == ("a", "o", 0.5, 9.7)
    for x in (math.nan, math.inf):
        with pytest.raises(ValueError):
            clip_va({"1:1_0": [("a", "o", x, 5.0)]})


def test_fast_cf1_does_not_clip(official):
    gold = [{"ID": "1:1_0", "Triplet": [{"Aspect": "a", "Opinion": "o", "VA": "9.00#9.00"}]}]
    pred = {"1:1_0": [("a", "o", 9.2, 9.0)]}
    assert fast_cf1(pred, records_to_dict(gold, 2)) == 0
    assert score(to_records(pred, 2), gold, 2, official["script"])["cF1"] == 0
    assert fast_cf1(clip_va(pred), records_to_dict(gold, 2)) == 1


def test_fast_cf1_rounds_numpy_like_official(official):
    # Values for which round() in numpy differs from "%.2f".
    values = [x for x in (np.float64(k) / 1000 for k in range(1005, 9000, 10)) if float(round(x, 2)) != float("%.2f" % x)]
    assert values
    gold = [{"ID": f"{i}:1_0", "Triplet": [{"Aspect": "a", "Opinion": "o", "VA": "5.00#5.00"}]} for i in range(len(values))]
    pred = {f"{i}:1_0": [("a", "o", x, x)] for i, x in enumerate(values)}
    official_f1 = score(to_records(pred, 2), gold, 2, official["script"])["cF1"]
    assert fast_cf1(pred, records_to_dict(gold, 2)) == pytest.approx(official_f1, abs=1e-12)


# --- voting ---

def test_vote_majority_and_mean():
    s = [[("a", "o", 8.0, 7.0), ("b", "o", 5.0, 5.0)], [("a", "o", 6.0, 6.0)], []]
    assert vote(s) == [("a", "o", 7.0, 6.5)]
    assert {t[0] for t in vote(s, threshold=1)} == {"a", "b"}
    assert vote(s, threshold=3) == []


def test_vote_default_threshold():
    t = ("a", "o", 5.0, 5.0)
    assert vote([[t]] * 7 + [[]] * 8) == []
    assert vote([[t]] * 8 + [[]] * 7) == [t]
    assert vote([[t]] * 5 + [[]] * 5) == []  # 10 answers need 6


def test_vote_mean_is_exact():
    from fractions import Fraction
    values = [7.1, 8.3, 6.6, 7.7, 8.2, 7.9, 8.05, 6.35]
    (t,) = vote([[("a", "o", v, v)] for v in values])
    assert t[-1] == float(sum(map(Fraction, values)) / len(values))


def test_vote_category_is_part_of_key():
    s = [[("a", "FOOD", "o", 5.0, 5.0)], [("a", "FOOD", "o", 7.0, 5.0)], [("a", "DRINKS", "o", 1.0, 1.0)]]
    assert vote(s) == [("a", "FOOD", "o", 6.0, 5.0)]


def test_vote_repeats_and_case():
    s = [[("a", "o", 8.0, 8.0), ("a", "o", 2.0, 2.0)], [], []]
    assert vote(s) == []
    assert vote(s, one_vote_per_sample=False) == [("a", "o", 5.0, 5.0)]
    s = [[("A", "o", 8.0, 8.0)], [("a", "o", 6.0, 6.0)], []]
    assert vote(s) == vote(s, ignore_case=True) == [("A", "o", 7.0, 7.0)]
    assert vote(s, ignore_case=False) == []


def test_vote_default_has_no_case_duplicates():
    # Two spellings within one answer are one vote, the first occurrence is used.
    s = [[("A", "o", 8.0, 8.0), ("a", "O", 2.0, 2.0)], [], []]
    assert vote(s) == []
    s = [[("A", "o", 8.0, 8.0)]] * 2 + [[("a", "o", 6.0, 6.0)]] * 2
    assert vote(s, threshold=2) == [("A", "o", 7.0, 7.0)]
    assert len(vote(s, threshold=2, ignore_case=False)) == 2


# --- shift and bootstrap ---

def test_shift():
    gold = {"1:1_0": [("a", "o", 7.0, 5.0)], "2:1_1": [("b", "o", 7.0, 6.0)], "2:2_2": [("c", "o", 7.0, 6.0)]}
    pred = {"1:1_0": [("A", "o", 7.0, 6.0)], "2:1_1": [("b", "o", 7.0, 6.5), ("x", "o", 7.0, 1.2)], "2:2_2": []}
    est = estimate_arousal_shift(pred, gold, 2)
    assert est["b"] == pytest.approx(0.75) and est["n_pairs"] == 2 and est["se"] > 0
    assert estimate_arousal_shift(pred, to_records(gold, 2), 2) == est
    shifted = apply_arousal_shift(pred, 0.75)
    assert shifted["2:1_1"] == [("b", "o", 7.0, 5.75), ("x", "o", 7.0, 1.0)]
    assert pred["1:1_0"][0][-1] == 6.0
    assert apply_arousal_shift({"1:1_0": [("a", "o", 5.0, 8.9)]}, -1)["1:1_0"][0][-1] == 9.0
    boot = bootstrap_arousal_shift(pred, gold, 2)
    assert boot.std(ddof=1) == est["se"]


def test_shift_clips_both_and_rejects_nan():
    assert apply_arousal_shift({"1:1_0": [("a", "o", 9.4, 5.0)]}, 1) == {"1:1_0": [("a", "o", 9.0, 4.0)]}
    for t, b in ((("a", "o", 5.0, math.nan), 1), (("a", "o", math.nan, 5.0), 1), (("a", "o", 5.0, 5.0), math.nan)):
        with pytest.raises(ValueError):
            apply_arousal_shift({"1:1_0": [t]}, b)


def test_shift_few_reviews():
    gold = {"1:1_0": [("a", "o", 7.0, 5.0)], "1:2_1": [("b", "o", 7.0, 5.0)], "2:1_2": [("c", "o", 7.0, 5.0)]}
    one = {"1:1_0": [("a", "o", 7.0, 6.0)], "1:2_1": [("b", "o", 7.0, 8.0)]}
    est = estimate_arousal_shift(one, gold, 2)
    assert est["b"] == 2 and est["n_pairs"] == 2 and est["n_reviews"] == 1 and est["se"] == math.inf
    with pytest.raises(ValueError, match="No tuples match gold"):
        estimate_arousal_shift({"1:1_0": [("x", "o", 7.0, 6.0)]}, gold, 2)


def test_bootstrap():
    gold = {f"{i}:{j}_0": [("a", "o", 5.0, 5.0)] for i in range(30) for j in range(2)}
    worse = {sid: ([] if int(sid.split(":")[0]) % 3 == 0 else ts) for sid, ts in gold.items()}
    same = paired_bootstrap(worse, worse, gold, n_boot=200)
    assert same["diff"] == same["ci_low"] == same["ci_high"] == 0
    r = paired_bootstrap(worse, gold, gold, n_boot=1000, seed=1)
    assert r == paired_bootstrap(worse, gold, gold, n_boot=1000, seed=1)
    assert r["n_reviews"] == 30  # two sentences of a review are one resampling unit
    assert r["diff"] == pytest.approx(1 - fast_cf1(worse, gold))
    assert 0 < r["ci_low"] < r["diff"] < r["ci_high"]
    a, b = review_counts(worse, gold), review_counts(gold, gold)
    multi = bootstrap_diff_counts(np.stack([a, b]), b, n_boot=1000, seed=1)
    assert multi["diff"] == pytest.approx(r["diff"] / 2)
