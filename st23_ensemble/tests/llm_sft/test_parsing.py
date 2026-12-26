import random
from pathlib import Path

import pytest

from llm_sft.parsing import clean_tuples
from llm_sft.parsing import parse_answer as parse_full

ROOT = Path(__file__).resolve().parents[2]
TEXT = "Понравилась сама еда, повар - чудо! Кафе 'У Палыча' тоже ничего."


def parse_answer(text, subtask):
    return parse_full(text, subtask)[0]


def test_normal_answer():
    raw = parse_answer("[('еда', 'Понравилась', '7.25', '6.75'), ('повар', 'чудо', '7.67', '7')]", 2)
    assert raw == [("еда", "Понравилась", "7.25", "6.75"), ("повар", "чудо", "7.67", "7")]
    assert clean_tuples(raw, TEXT) == ([("еда", "Понравилась", 7.25, 6.75), ("повар", "чудо", 7.67, 7.0)], [])


def test_st3_and_category_is_not_a_quote():
    raw = parse_answer("[('еда', 'FOOD#QUALITY', 'Понравилась', '7.25', '6.75')]", 3)
    assert clean_tuples(raw, TEXT)[0] == [("еда", "FOOD#QUALITY", "Понравилась", 7.25, 6.75)]


def test_drop_reasons():
    raw = parse_answer("[('еда', 'вкусная', '7.00', '6.00'), ('NULL', 'чудо', '7.00', '6.00'), "
                       "('ПОВАР', 'чудо', '7.00', '6.00'), ('ПОВАР', 'чудо', '5.00', '5.00')]", 2)
    kept, dropped = clean_tuples(raw, TEXT)
    assert kept == [("ПОВАР", "чудо", 7.0, 6.0)]
    assert [d["reason"] for d in dropped] == ["not_in_text", "null", "duplicate"]


@pytest.mark.parametrize("text", ["", "[]", "нет мнений", "[('еда', 'Понр", "[('еда',)]", "[[1, 2], 3]", "(" * 500])
def test_broken_answers_give_nothing(text):
    assert clean_tuples(parse_answer(text, 2), TEXT)[0] == []


def test_truncated_answer_is_lost_like_authors():
    found, rejected = parse_full("[('еда', 'Понравилась', '7.25', '6.75'), ('повар', 'чу", 2)
    assert found == [] and [r["reason"] for r in rejected] == ["unparsed"]


def test_rejected_pieces_are_counted():
    found, rejected = parse_full("[('еда', 'Понравилась', '7.25', '6.75'), ('повар', 'чудо', 'x', '7')]", 2)
    assert len(found) == 1 and rejected[0]["reason"] == "unparsed"
    # Numbers instead of strings match the authors' template, a non-string aspect does not.
    assert len(parse_answer("[('еда', 'Понравилась', 7.25, 6.75)]", 2)) == 1
    assert parse_full("[(5, 'Понравилась', '7.25', '6.75')]", 2)[1][0]["reason"] == "bad_type"


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_va_is_dropped(value):
    kept, dropped = clean_tuples([("еда", "Понравилась", value, "6.75"), ("повар", "чудо", "12", "0")], TEXT)
    assert kept == [("повар", "чудо", 9.0, 1.0)] and dropped[0]["reason"] == "bad_va"


def test_double_quoted_strings():
    raw = parse_answer(str([("Кафе 'У Палыча'", "ничего", "6.00", "5.00")]), 2)
    assert clean_tuples(raw, TEXT)[0] == [("Кафе 'У Палыча'", "ничего", 6.0, 5.0)]


def test_same_result_as_authors(official):
    """Comparison with helper.py on the train annotation and on answers corrupted by random edits."""
    pytest.importorskip("torch")
    helper_path = ROOT.parent / "external" / "nchellwig-dimabsa" / "helper.py"
    if not helper_path.is_file():
        pytest.skip("external/nchellwig-dimabsa not found")
    from dimabsa.data import load_gold
    from llm_sft.prompting import label_text, load_get_prompt
    helper = load_get_prompt(helper_path).__globals__
    rng, n, nonempty = random.Random(0), 0, 0
    junk = ["'", '"', "(", ")", "[", "]", ", ", "\\'", "9.999", "0.5", "NULL", " ", "), (", "], [", "\n"]
    for subtask, lang in ((2, "rus"), (3, "rus"), (2, "tat"), (3, "tat")):
        for r in load_gold(official["track_a"], subtask, lang, "restaurant", "train"):
            base = label_text(r, subtask)
            variants = [base, base.replace("(", "[").replace(")", "]"), base[: rng.randrange(len(base))]]
            for _ in range(6):
                i = rng.randrange(len(base))
                variants.append(base[:i] + rng.choice(junk) + base[i + rng.randrange(3):])
            for text in variants:
                try:
                    out = helper["convert_tuples_to_output_format"](
                        helper["parse_label_string"](text, subtask=subtask), r["ID"], subtask=subtask, text=r["Text"])
                    key = "Triplet" if subtask == 2 else "Quadruplet"
                    want = [tuple(q[k] for k in ("Aspect", "Category", "Opinion") if k in q)
                            + tuple(float(x) for x in q["VA"].split("#")) for q in out[key]]
                except Exception:
                    want = []  # this is what format_predictions of the authors does
                got = clean_tuples(parse_answer(text, subtask), r["Text"])[0]
                assert got == want, text
                n, nonempty = n + 1, nonempty + bool(want)
    assert n > 40000 and nonempty > n // 2
