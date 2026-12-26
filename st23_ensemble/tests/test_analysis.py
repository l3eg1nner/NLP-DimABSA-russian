import pytest

from dimabsa.analysis import breakdown, category_pairs, contested, drop_category, matched_arousal, perfect

GOLD = {"r:1": [("еда", "FOOD#QUALITY", "вкусная", 7.0, 6.0), ("чай", "DRINKS#QUALITY", "горячий", 6.0, 5.0)]}
PRED = {"r:1": [("Еда", "FOOD#QUALITY", "вкусная", 8.0, 7.0), ("чай", "FOOD#QUALITY", "горячий", 6.0, 5.0), ("стол", "AMBIENCE#GENERAL", "мал", 3.0, 5.0)]}


def test_breakdown_is_a_product():
    x = breakdown(PRED, GOLD)
    assert (x["n_pred"], x["n_pairs"], x["category"]) == (3, 2, 0.5)
    assert x["pair_f1"] == pytest.approx(0.8)
    assert x["cf1"] == pytest.approx(x["pair_f1"] * x["category"] * x["va"])


def test_perfect_category_and_va():
    x = breakdown(perfect(PRED, GOLD, category=True), GOLD)
    assert x["category"] == 1 and x["va"] < 1
    assert breakdown(perfect(PRED, GOLD, category=True, va=True), GOLD)["cf1"] == pytest.approx(0.8)
    assert perfect(PRED, GOLD) == PRED


def test_drop_category_keeps_first_of_repeated_pair():
    twice = {"r:1": [("еда", "FOOD#QUALITY", "вкусная", 7.0, 6.0), ("еда", "FOOD#PRICES", "вкусная", 1.0, 1.0)]}
    assert drop_category(twice) == {"r:1": [("еда", "вкусная", 7.0, 6.0)]}
    assert len(category_pairs(PRED, GOLD)) == 2


def test_contested_counts_what_the_mix_changes():
    a, b = ("еда", "вкусная", 7.0, 6.0), ("стол", "мал", 3.0, 5.0)
    gold = {"r:1": [a]}
    first = [{"r:1": [a, b]}, {"r:1": [b]}, {"r:1": [b]}]  # a has 1 vote out of 3, b has 3 out of 3
    second = [{"r:1": [a]}] * 3
    assert contested(first, second, gold) == {"both": (0, 0), "dropped": (0, 1), "added": (1, 0)}


def test_matched_arousal_splits_by_gold_polarity():
    x = matched_arousal(PRED, GOLD)
    assert x["gold"]["positive"].tolist() == [6.0] and x["pred"]["positive"].tolist() == [7.0] and not len(x["pred"]["negative"])
