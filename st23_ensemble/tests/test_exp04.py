"""Experiment 04: the rules on hand-made examples and an end-to-end run on published answers in the format of experiment 03."""
import gzip
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from dimabsa.bootstrap import bootstrap_diff_counts, review_counts, review_weights
from dimabsa.data import load_gold, read_jsonl, records_to_dict
from dimabsa.evaluate import fast_cf1
from dimabsa.shift import apply_arousal_shift, estimate_arousal_shift
from llm_sft.config import DIMABSA_COMMIT, RunConfig

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "04_mistral_gemma_ensemble_st2"
spec = importlib.util.spec_from_file_location("exp04_run", EXP / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
CFG = json.loads((EXP / "config.json").read_text(encoding="utf-8"))
run.NOISE_DRAWS = 10  # 200 in run.py: the sampling noise is only a diagnostic, fewer draws keep the tests fast


def answers(*lists):
    """Answers of one model to sentence r:1."""
    return [{"r:1": list(ts)} for ts in lists]


def t(a="еда", o="вкусная", v=7.0, ar=6.0):
    return (a, o, v, ar)


# ---------- Voting ----------
@pytest.mark.parametrize("members, yes, kept", [
    ({"M0": 15}, 8, True), ({"M0": 15}, 7, False), ({"M0": 30}, 16, True), ({"M0": 30}, 15, False)])
def test_strict_majority_with_empty_answers_in_denominator(members, yes, kept):
    n = members["M0"]
    pred = run.build_system(members, {"M0": answers(*[[t()]] * yes, *[[]] * (n - yes))})
    assert bool(pred["r:1"]) is kept


def test_mix_takes_answers_0_to_14_and_ignores_case():
    # Only the first 15 answers of Mistral vote: 10 for "Еда", answers 15–29 are not counted. Gemma gives 6 for "еда"».
    m = answers(*[[t("Еда", v=8.0)]] * 10, *[[]] * 5, *[[t("сервис")]] * 15)
    g = answers(*[[t("еда", v=4.0)]] * 6, *[[]] * 9)
    members = {"M0": 15, "G0": 15}
    pred = run.build_system(members, {"M0": m, "G0": g})["r:1"]
    assert [p[:2] for p in pred] == [("Еда", "вкусная")]  # 16 votes out of 30, spelling of the first answer
    assert pred[0][2] == pytest.approx((10 * 8 + 6 * 4) / 16)
    assert run.build_system(members, {"M0": m, "G0": g}, ignore_case=False)["r:1"] == []
    with pytest.raises(ValueError, match="Fewer"):
        run.build_system({"G0": 30}, {"G0": g})


def test_va_clipped():
    assert run.build_system({"M0": 15}, {"M0": answers(*[[t(v=9.5, ar=0.5)]] * 15)})["r:1"] == [t(v=9.0, ar=1.0)]


def test_config_follows_the_fixed_rules():
    s = CFG["systems"]
    assert {n: sum(x.values()) for n, x in s.items()} == {
        "M0": 15, "M1": 15, "G0": 15, "G1": 15, "M0x30": 30, "M1x30": 30, "M0+M1": 30,
        "M0+G0": 30, "M1+G1": 30, "M0+G1": 30, "M1+G0": 30}
    assert all(k == 15 for n, x in s.items() if "+" in n for k in x.values())
    assert CFG["main_pairs"] == ["M0+G0", "M1+G1"] and CFG["shift_min_se_ratio"] == 3


# ---------- Shift ----------
def test_shift_constant_and_leave_one_review_out():
    gold = {"a:1": [t(ar=5.0)], "b:1": [t(ar=5.0)], "c:1": [t(ar=5.0)]}
    pred = {"a:1": [t(ar=6.0)], "b:1": [t(ar=7.0)], "c:1": [t(ar=8.0), t("лишний")]}
    assert estimate_arousal_shift(pred, gold, 2, n_boot=200)["b"] == pytest.approx(2.0)
    loo = run.loo_shifted(pred, gold)
    # b without review a = (2+3)/2, b without b = (1+3)/2, b without c = (1+2)/2
    assert [loo[s][0][3] for s in gold] == pytest.approx([3.5, 5.0, 6.5])
    assert loo["c:1"][1][3] == pytest.approx(4.5)  # unmatched tuples are shifted too


def test_three_se_rule_is_strict():
    assert run.shift_passes(-0.61, 0.2, 3) and run.shift_passes(0.61, 0.2, 3)
    assert not run.shift_passes(0.75, 0.25, 3)  # exactly three SE
    assert not run.shift_passes(5.0, float("inf"), 3)


# ---------- Bootstrap ----------
def toy_corpus(n=12):
    rng = np.random.default_rng(0)
    gold = {f"{i}:1": [t(v=6.0, ar=5.0), t("сервис", "хороший", 7.0, 6.0)] for i in range(n)}

    def system(p):
        return {s: [x[:2] + (x[2], min(9.0, x[3] + 1 + rng.normal() / 3)) for x in g if rng.random() < p] or [t("мимо")]
                for s, g in gold.items()}
    return gold, [system(p) for p in (0.9, 0.5, 0.7)]


def test_difference_averages_inside_each_resample():
    gold, (a, b, c) = toy_corpus()
    counts = [review_counts(p, gold) for p in (a, b, c)]
    w = review_weights(len(gold), 500, 7)
    s = run.Scores({k: fast_cf1(p, gold) for k, p in zip("abc", (a, b, c))}, {k: run.boot_cf1(x, w) for k, x in zip("abc", counts)})
    got = run.difference(s, ["a", "b"], s, ["c"])
    want = bootstrap_diff_counts(counts[2], np.stack(counts[:2]), n_boot=500, seed=7)
    assert [got[k] for k in ("diff", "ci_low", "ci_high")] == pytest.approx([want[k] for k in ("diff", "ci_low", "ci_high")])


def test_shifted_bootstrap_uses_its_own_b_in_each_resample():
    gold, (a, *_) = toy_corpus()
    b = np.array([0.0, 0.7, 1.3])
    got = run.boot_cf1_shifted(a, gold, np.ones((3, len(gold))), b)
    assert got == pytest.approx([fast_cf1(apply_arousal_shift(a, x), gold) for x in b], abs=1e-6)


# ---------- Rejection of Gemma ----------
@pytest.mark.parametrize("highs, rejected", [((-0.01, -0.02), True), ((-0.01, 0.001), False), ((0.0, -0.01), False), ((0.1, 0.2), False)])
def test_gemma_rejected_only_if_both_intervals_below_zero(highs, rejected):
    assert run.gemma_rejected([{"ci_low": -0.5, "ci_high": h} for h in highs]) is rejected


def decide_toy(gemma_good):
    """All systems are equal except the two main pairs: with a good Gemma the pair equals gold, with a bad one it loses tuples."""
    gold = {f"{i}:1": [t(ar=5.0), t("сервис", "хороший", 7.0, 5.0)] for i in range(10)}
    one = {s: [g[0][:3] + (6.0 if i % 2 else 5.8,)] for i, (s, g) in enumerate(gold.items())}
    worse = {s: one[s] if s in ("0:1", "1:1", "2:1") else [] for s in gold}
    preds = {n: one for n in CFG["systems"]}
    for p, good in zip(CFG["main_pairs"], gemma_good):
        preds[p] = gold if good else worse
    return run.decide({**CFG, "n_boot": 300}, preds, gold)


def test_decide_main_system():
    d = decide_toy((False, False))
    assert d["gemma"]["rejected"] is True and d["main_systems"] == ["M0+M1"]
    d = decide_toy((False, True))
    assert d["gemma"]["rejected"] is False and d["main_systems"] == ["M0+G0", "M1+G1"]
    assert d["arousal_shift"]["M0+M1"]["b"] == pytest.approx(0.9) and d["arousal_shift"]["M0+M1"]["apply"] is True
    assert d["arousal_shift"]["M1+G1"]["b"] == 0 and d["arousal_shift"]["M1+G1"]["apply"] is False


# ---------- Comparisons and report ----------
def test_two_mistral_always_compared_with_one():
    s = run.Scores({n: i / 100 for i, n in enumerate(CFG["systems"])}, {n: np.full(5, i / 100) for i, n in enumerate(CFG["systems"])})
    rows = [r for r in run.comparisons(CFG, {"without_shift": (s, s)}) if r["new"] == ["M0+M1"]]
    assert [(r["kind"], r["base"]) for r in rows] == [("mistral_30", ["M0x30", "M1x30"]), ("mistral_15", ["M0", "M1"])]
    assert rows[0]["without_shift"]["diff"] == pytest.approx(s.point["M0+M1"] - (s.point["M0x30"] + s.point["M1x30"]) / 2)


def test_polarity_diagnostic_by_hand():
    gold = {"a:1": [t(v=5.0, ar=5.0), t("сервис", v=4.9, ar=7.0), t("пропущен", v=2.0)]}
    pred = {"a:1": [t(v=5.0, ar=6.0), t("сервис", v=4.9, ar=7.0), t("лишний", v=3.0)]}
    d = run.polarity_diagnostic(pred, apply_arousal_shift(pred, 1.0), gold)
    far = 1 - 1 / np.sqrt(128)
    assert d["positive"] == {"n_pairs": 1, "without_shift": {"arousal_error": 1.0, "va_quality": pytest.approx(far)},
                             "final": {"arousal_error": 0.0, "va_quality": 1.0}}
    assert d["negative"] == {"n_pairs": 1, "without_shift": {"arousal_error": 0.0, "va_quality": 1.0},
                             "final": {"arousal_error": -1.0, "va_quality": pytest.approx(far)}}
    only_positive = run.polarity_diagnostic(pred, pred, {"a:1": gold["a:1"][:1]})
    assert only_positive["negative"] == {"n_pairs": 0, "without_shift": None, "final": None}
    assert "| M0+G0 | < 5 | 0 | — | — | — | — |" in run.polarity_table({"M0+G0": only_positive}, {"M0+G0": {"apply": True}})


# ---------- Diagnostics after test ----------
def test_polarity_worse_counts_pairs_that_lost_va_quality():
    gold = {"a:1": [t(v=6.0, ar=5.0), t("сервис", v=6.0, ar=7.0), t("цена", v=3.0, ar=5.0), t("зал", v=3.0, ar=4.0)]}
    pred = {"a:1": [t(v=6.0, ar=6.0), t("сервис", v=6.0, ar=7.0), t("цена", v=3.0, ar=5.0), t("зал", v=3.0, ar=5.5)]}
    d = run.polarity_worse(pred, apply_arousal_shift(pred, 1.0), gold)
    assert d["positive"] == {"n_pairs": 2, "n_worse": 1, "share_worse": 0.5}  # "сервис" moved from 7 to 6
    assert d["negative"] == {"n_pairs": 2, "n_worse": 1, "share_worse": 0.5}  # "цена" is worse, "зал" is better
    assert run.polarity_worse(pred, pred, {"a:1": gold["a:1"][:1]})["negative"]["share_worse"] is None


def noise_toy():
    """Mistral: 30 answers, arousal is too high by 2 in even-numbered answers and by 1 in odd ones. Gemma: 15 answers without errors."""
    gold = {f"{r}:{i}": [t(ar=5.0), t("сервис", "быстрый", 6.0, 4.0)] for r in range(8) for i in (1, 2)}
    def answer(extra):
        return {s: [x[:3] + (x[3] + extra,) for x in g] for s, g in gold.items()}
    mistral = [answer(2.0 if k % 2 == 0 else 1.0) for k in range(30)]
    gemma = [answer(0.0) for _ in range(15)]
    both = {"M0": {"dev": mistral, "test": mistral}, "G0": {"dev": gemma, "test": gemma},
            "M1": {"dev": mistral, "test": mistral}, "G1": {"dev": gemma, "test": gemma}}
    return gold, both


def test_subset_system_votes_chosen_mistral_answers_with_first_gemma():
    gold, both = noise_toy()
    cfg = {**CFG, "n_boot": 300}
    r = run.subset_system(both["M0"], both["G0"], run.ALT_SAMPLES, gold, gold, cfg)
    want = run.vote_pool([both["M0"]["test"][k] for k in range(15, 30)] + both["G0"]["test"][:15])
    assert r["preds"]["test"] == want
    # among 15–29 there are eight odd (+1) and seven even (+2) numbers: the mean excess is (8 + 14) / 30
    assert r["b"] == pytest.approx(22 / 30) and r["apply"] is True
    assert r["final"] == pytest.approx(1.0) and r["without_shift"] == pytest.approx(fast_cf1(want, gold))


def test_generation_noise_draws_are_reproducible_and_independent_by_pair():
    gold, both = noise_toy()
    cfg = {**CFG, "n_boot": 200}
    a = run.generation_noise(both, ["M0+G0", "M1+G1"], gold, gold, cfg, draws=6, seed=5)
    assert a == run.generation_noise(both, ["M0+G0", "M1+G1"], gold, gold, cfg, draws=6, seed=5)
    x, y = a["pairs"]["M0+G0"], a["pairs"]["M1+G1"]
    assert x["without_shift"] != y["without_shift"]  # same data, different draws
    # without the shift cF1 depends on the number of even answers in the draw; we check the first draw
    first = sorted(np.random.default_rng([5, 0]).choice(30, 15, replace=False).tolist())
    assert x["without_shift"][0] == pytest.approx(run.subset_system(both["M0"], both["G0"], first, gold, gold, cfg)["without_shift"])
    mean = np.mean([x["final"], y["final"]], axis=0)
    assert a["mean_of_pairs"]["final"]["mean"] == pytest.approx(mean.mean())
    assert a["mean_of_pairs"]["final"]["sd"] == pytest.approx(mean.std(ddof=1))
    assert x["summary"]["final"]["mean"] == pytest.approx(1.0) and x["summary"]["final"]["sd"] == pytest.approx(0, abs=1e-12)
    assert x["n_shift_applied"] == 6


def test_generation_noise_is_zero_for_identical_answers():
    gold, both = noise_toy()
    same = [both["M0"]["test"][0]] * 30
    both = {**both, "M0": {"dev": same, "test": same}}
    a = run.generation_noise(both, ["M0+G0"], gold, gold, {**CFG, "n_boot": 200}, draws=4, seed=1)
    assert a["pairs"]["M0+G0"]["summary"]["without_shift"]["sd"] == 0


# ---------- Reading of runs ----------
MINI = {**CFG, "n_sentences": {"dev": 2, "test": 3}}


RECIPE = {k: v for k, v in RunConfig().to_dict().items() if k in (*run.SHARED_TRAIN, *run.SHARED_GENERATION, "warmup_steps")}


def write_run(folder: Path, role: str, rows: dict, zipped=True, meta=None, **over) -> Path:
    """A folder or an archive with the structure produced by runner.pack_results. rows: parsed answers for dev and test."""
    cfg = {**RECIPE, **CFG["run_requirements"], **CFG["runs"][role], "gen_seed": {"M": 100, "G": 200}[role[0]] + int(role[1]), **over}
    stage = folder / (f"{cfg['model_key']}_rus-restaurant_st2_{cfg['data_mode']}_seed{cfg['seed']}"
                      + ("_smoke" if cfg["smoke_test"] else "") + "_results")
    res = stage / f"results_genseed{cfg['gen_seed']}"
    res.mkdir(parents=True)
    for p in (stage / "config.json", res / "config.json"):
        p.write_text(json.dumps(cfg), encoding="utf-8")
    identity = {k: cfg[k] for k in ("model_key", "seed", "data_mode", "smoke_test", "epochs", "subtask", "lang", "domain",
                                    "backend", "lora_r", "lora_alpha", "learning_rate", "effective_batch", "warmup_steps")}
    identity["data_commit"] = DIMABSA_COMMIT
    (stage / "train_meta.json").write_text(json.dumps({"identity": {**identity, **(meta or {})}}), encoding="utf-8")
    for split, lines in rows.items():
        (res / f"parsed_answers_{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines), encoding="utf-8")
    if not zipped:
        return stage
    archive = shutil.make_archive(str(stage), "zip", folder, stage.name)
    shutil.rmtree(stage)
    return Path(archive)


def mini_rows(role, n=None):
    n = n or CFG["runs"][role]["n_samples"]
    return {s: [{"id": f"{i}:1", "sample": k, "tuples": [[role, "x", 5.0, 5.0]], "dropped": []}
                for i in range(MINI["n_sentences"][s]) for k in range(n)] for s in ("dev", "test")}


def mini_runs(folder, skip=(), **kw):
    for role in CFG["runs"]:
        if role not in skip:
            write_run(folder, role, mini_rows(role), **kw)


def test_find_runs_zip_folder_and_gz_give_same_hashes(tmp_path):
    a, b = tmp_path / "zip", tmp_path / "dir"
    mini_runs(a)
    mini_runs(b, zipped=False)
    # A flat folder, as in experiment 02, with compressed answers.
    old = next(b.glob("gemma*seed1*"))
    flat = b / "run_G1"
    flat.mkdir()
    for p in [*old.glob("results_*/*"), old / "train_meta.json"]:
        shutil.move(p, flat / p.name)
    shutil.rmtree(old)
    big = flat / "parsed_answers_test.jsonl"
    Path(f"{big}.gz").write_bytes(gzip.compress(big.read_bytes()))
    big.unlink()
    (files, info), (_, info_dir) = run.find_runs(a, MINI), run.find_runs(b, MINI)
    assert list(files) == ["M0", "M1", "G0", "G1"] and info == info_dir
    shutil.copytree(b, a, dirs_exist_ok=True)  # an archive next to its unpacked copy
    assert run.find_runs(a, MINI)[1] == info


def test_missing_runs_are_listed(tmp_path):
    mini_runs(tmp_path, skip=("M1", "G1"))
    with pytest.raises(SystemExit) as e:
        run.find_runs(tmp_path, MINI)
    text = str(e.value)
    assert "Runs found: G0, M0" in text and "M1: mistral-small-3.2-24b, training seed 1, 30 answers" in text
    assert "G1: gemma-3-27b" in text and "  M0:" not in text


@pytest.mark.parametrize("change, message", [
    ({"smoke_test": True}, "smoke_test = True"), ({"data_mode": "train_dev"}, "data_mode = 'train_dev'"),
    ({"n_samples": 14}, "n_samples = 14"), ({"seed": 2}, "training seed 2"), ({"model_key": "qwen"}, "model 'qwen'"),
    ({"meta": {"seed": 0}}, "seed = 0 in the trained adapter"), ({"meta": {"data_mode": "train_dev"}}, "in the trained adapter")])
def test_wrong_run_is_rejected(tmp_path, change, message):
    mini_runs(tmp_path, skip=("G1",))
    write_run(tmp_path, "G1", mini_rows("G1"), **change)
    with pytest.raises(SystemExit, match=message):
        run.find_runs(tmp_path, MINI)


def test_incomplete_test_is_found_without_parsing_it(tmp_path):
    mini_runs(tmp_path, skip=("G1",))
    rows = mini_rows("G1")
    rows["test"].pop()
    write_run(tmp_path, "G1", rows)
    with pytest.raises(SystemExit, match="test: 44 answers, expected 45"):
        run.find_runs(tmp_path, MINI)


def test_run_without_dev_names_the_real_reason(tmp_path):
    """This is what the archive of experiment 02 looks like: trained on train+dev, answers only for test."""
    write_run(tmp_path, "M0", {"test": mini_rows("M0")["test"]}, data_mode="train_dev")
    with pytest.raises(SystemExit, match="data_mode = 'train_dev', expected 'train_only'.*file not found: parsed_answers_dev.jsonl"):
        run.find_runs(tmp_path, MINI)


def test_broken_zip_smoke_next_to_full_and_dependent_runs(tmp_path, capsys):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    mini_runs(a)
    write_run(a, "G1", mini_rows("G1", 3), smoke_test=True)
    (a / "broken_results.zip").write_bytes(b"PK")
    assert len(run.find_runs(a, MINI)[0]) == 4
    assert "broken_results.zip: cannot be read" in (out := capsys.readouterr().out) and "_smoke_results.zip" in out

    mini_runs(b, skip=("M1",))
    write_run(b, "M1", mini_rows("M1"), gen_seed=100)
    with pytest.raises(SystemExit, match="M0 and M1 have the same gen_seed 100"):
        run.find_runs(b, MINI)

    mini_runs(c, skip=("G1",))
    write_run(c, "G1", mini_rows("G0"))
    with pytest.raises(SystemExit, match="G0 and G1 have identical answers"):
        run.find_runs(c, MINI)


def test_shared_fields_exist_in_run_config():
    assert set(run.SHARED_TRAIN) <= RunConfig().train_identity().keys()
    assert set(run.SHARED_GENERATION) <= RunConfig().gen_identity("x").keys()


@pytest.mark.parametrize("changes, message", [
    ({"G1": {"meta": {"warmup_steps": 9}}}, "two seeds of one model: warmup_steps = 5 for G0 and 9 for G1"),
    ({"M1": {"meta": {"data_digest": "x"}}}, "two seeds of one model: data_digest = None for M0 and 'x' for M1"),
    ({"G0": {"lora_r": 32}, "G1": {"lora_r": 32}}, "different models: lora_r = 64 for M0 and 32 for G0"),
    ({"G0": {"meta": {"data_commit": "x"}}, "G1": {"meta": {"data_commit": "x"}}}, "different models: data_commit"),
    ({"M1": {"max_new_tokens": 256}}, "generation: max_new_tokens = 512 for M0 and 256 for M1"),
    ({"G0": {"max_new_tokens": 256}, "G1": {"max_new_tokens": 256}}, "generation: max_new_tokens = 512 for M0 and 256 for G0")])
def test_different_recipes_are_rejected(tmp_path, changes, message):
    for role in CFG["runs"]:
        write_run(tmp_path, role, mini_rows(role), **changes.get(role, {}))
    with pytest.raises(SystemExit, match=message):
        run.find_runs(tmp_path, MINI)


def test_model_specific_fields_may_differ(tmp_path):
    for role in CFG["runs"]:
        write_run(tmp_path, role, mini_rows(role), meta={"revision": role[0], "data_digest": role[0]})
    assert len(run.find_runs(tmp_path, MINI)[0]) == 4


def test_missing_recipe_field_is_rejected(tmp_path, monkeypatch):
    mini_runs(tmp_path)
    monkeypatch.setattr(run, "SHARED_TRAIN", (*run.SHARED_TRAIN, "no_such"))
    with pytest.raises(SystemExit, match="M0: train_meta.json has no field no_such"):
        run.find_runs(tmp_path, MINI)


def test_answers_are_ordered_by_sample_number(tmp_path):
    records = [{"ID": f"{i}:1", "Text": "m0 x"} for i in range(2)]
    rows = [{"id": f"{i}:1", "sample": k, "tuples": [["M0", "x", 5.0, float(k)]]} for i in range(2) for k in (2, 0, 1)]
    files = run.RunFiles(write_run(tmp_path / "ok", "M0", {"dev": rows}))
    got = run.load_answers(files, "dev", 3, records)
    assert [a["1:1"][0][3] for a in got] == [0.0, 1.0, 2.0]
    for name, bad, message in (("dup", rows[:-1] + rows[:1], "is repeated"), ("few", rows[:-1], "missing answers 1, unexpected 0"),
                               ("quote", rows[:-1] + [{**rows[-1], "tuples": [["none", "x", 5.0, 5.0]]}], "inexact quote")):
        files = run.RunFiles(write_run(tmp_path / name, "M0", {"dev": bad}))
        with pytest.raises(SystemExit, match=message):
            run.load_answers(files, "dev", 3, records)


def test_test_step_needs_decisions(tmp_path):
    with pytest.raises(SystemExit, match="run `run.py dev` first"):
        run.main(["test", "--out", str(tmp_path)])


# ---------- End-to-end run ----------
NAMES = {"M": "unsloth_Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit", "G": "unsloth_gemma-3-27b-it-bnb-4bit",
         "Q": "unsloth_Qwen3-32B-bnb-4bit"}


def published(split, model, seed=0, guidance="no"):
    base = ROOT.parent / "external/nchellwig-dimabsa/results"
    base = base / ("results_dev-train" if split == "dev" else f"results_test-train_dev/{seed}") / NAMES[model]
    return [records_to_dict(read_jsonl(base / f"2_rus_restaurant_0_temp0.8_{guidance}_guidance_run{i}.jsonl"), 2) for i in range(15)]


@pytest.fixture(scope="module")
def published_runs(official, tmp_path_factory):
    """Published answers in the format of experiment 03. This only checks that the script works, the numbers mean nothing:
    dev answers of Mistral do not exist and are replaced by Qwen; the second 15 answers almost repeat the first."""
    if not (ROOT.parent / "external/nchellwig-dimabsa/results").is_dir():
        pytest.skip("external/nchellwig-dimabsa not found, see README.md")
    folder = tmp_path_factory.mktemp("runs")
    parts = {"M0": (published("dev", "Q") + published("dev", "Q", guidance="with"), published("test", "M", 0) + published("test", "M", 1)),
             "M1": (published("dev", "Q", guidance="with") + published("dev", "Q"), published("test", "M", 2) + published("test", "M", 3)),
             "G0": (published("dev", "G"), published("test", "G", 0)),
             "G1": (published("dev", "G", guidance="with"), published("test", "G", 1))}
    for role, (dev, test) in parts.items():
        rows = {s: [{"id": i, "sample": k, "tuples": a[i], "dropped": []} for i in x[0] for k, a in enumerate(x)]
                for s, x in (("dev", dev), ("test", test))}
        write_run(folder, role, rows)
    return folder


@pytest.fixture
def quick_config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**CFG, "n_boot": 1000}, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def published_metrics(published_runs, tmp_path_factory):
    exp = run.Experiment({**CFG, "n_boot": 200}, published_runs)
    return exp.test(exp.dev())[0]


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_end_to_end_on_published_answers(published_runs, quick_config, official, tmp_path):
    out = tmp_path / "out"
    args = ["--runs", str(published_runs), "--config", str(quick_config), "--out", str(out)]
    run.main(["dev", *args])
    assert [p.name for p in out.iterdir()] == ["decisions.json"]
    run.main(["test", *args])
    first = snapshot(out)
    m = json.loads(first["metrics.json"])
    mix = m["test"]["systems"]["M0+G0"]
    assert round(100 * mix["case_sensitive_without_shift_cF1"], 2) == 59.98  # reference from experiment 01
    assert round(100 * m["test"]["systems"]["M0"]["case_sensitive_without_shift_cF1"], 2) == 57.21
    b, d = m["decisions"]["arousal_shift"], json.loads(first["decisions.json"])
    assert b == d["arousal_shift"]
    pair = [m["test"]["systems"][p]["final"]["cF1"] for p in CFG["main_pairs"]]
    assert m["test"]["main"]["final"]["cF1"] == pytest.approx(np.mean(pair))
    gold = records_to_dict(load_gold(official["track_a"], 2, "rus", "restaurant", "test"), 2)
    for state, name in (("without_shift", "test_M0+G0"), ("final", "test_M0+G0_shifted" if b["M0+G0"]["apply"] else "test_M0+G0")):
        saved = records_to_dict(read_jsonl(out / "predictions" / f"{name}.jsonl"), 2)
        assert fast_cf1(saved, gold) == pytest.approx(mix[state]["cF1"], abs=1e-8)  # the file has 8 digits

    diag = m["post_test_diagnostics"]
    assert set(diag["mistral_samples_15_29"]["pairs"]) == set(CFG["main_pairs"])
    assert len(diag["generation_noise"]["pairs"]["M0+G0"]["final"]) == run.NOISE_DRAWS
    assert "## Sampling noise (diagnostic, not used for selection)" in first["report.md"].decode()
    alt = diag["mistral_samples_15_29"]["pairs"]["M0+G0"]
    saved = records_to_dict(read_jsonl(out / "predictions" / f"diag_test_{alt['name']}.jsonl"), 2)
    assert fast_cf1(saved, gold) == pytest.approx(alt["without_shift"], abs=1e-8)

    run.main(["dev", *args])
    run.main(["test", *args])
    assert snapshot(out) == first

    # Decisions cannot be edited by hand, computed for other inputs or recomputed over existing ones.
    path = out / "decisions.json"
    d["arousal_shift"]["M0+G0"]["b"] += 0.1
    path.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="edited by hand"):
        run.main(["test", *args])
    with pytest.raises(SystemExit, match="not overwriting"):
        run.main(["dev", *args])
    path.write_bytes(first["decisions.json"])
    quick_config.write_text(json.dumps({**CFG, "n_boot": 999}), encoding="utf-8")
    with pytest.raises(SystemExit, match="config_sha256"):
        run.main(["test", *args])


@pytest.mark.parametrize("applied, rejected", [((), False), (("M0+G0",), False), (("M0+G0", "M1+G1"), False), ((), True), (("M0+M1",), True)])
def test_report_is_honest_about_skipped_shift(published_metrics, applied, rejected):
    """Only the decisions in ready metrics are changed: the text of the report is checked, not the numbers."""
    m = json.loads(json.dumps(published_metrics))
    main = ["M0+M1"] if rejected else CFG["main_pairs"]
    m["decisions"]["main_systems"], m["decisions"]["gemma"]["rejected"] = main, rejected
    for n in main:
        m["decisions"]["arousal_shift"][n]["apply"] = n in applied
        m["test"]["main_by_gold_polarity"].setdefault(n, m["test"]["main_by_gold_polarity"]["M0+G0"])
    lines = run.build_report(m).split("\n")
    result = next(x for x in lines if x.startswith("| **Main system, "))
    row = next(x for x in lines if x.startswith("| **main: "))
    if not applied:
        assert "shift not applied by the rule" in result and row.endswith("| — | — | not applied | — |")
    elif len(applied) < len(main):
        assert "shift applied only to M0+G0" in result and "shift applied only to M0+G0" in row
        assert "with arousal shift" not in result
    else:
        assert "with arousal shift" in result and "applied" not in result + row
    assert any(x.startswith("Gemma is dropped, the main system is M0+M1") for x in lines) is rejected
    assert any(x.startswith("Gemma is kept") for x in lines) is not rejected


def test_dev_step_does_not_parse_test(published_runs, quick_config, tmp_path, monkeypatch):
    """Garbage with the same number of lines instead of test answers, test gold cannot be opened: the decisions stay the same."""
    runs, real = tmp_path / "runs", run.load_gold
    for archive in published_runs.glob("*.zip"):
        shutil.unpack_archive(archive, runs)
    monkeypatch.setattr(run, "load_gold", lambda *a: pytest.fail("the dev step opened test") if a[-1] == "test" else real(*a))
    out = {}
    for name in ("good", "garbage"):
        if name == "garbage":
            for path in runs.glob("*/results_*/parsed_answers_test.jsonl"):
                path.write_text(f"not JSON {path}\n" * len(path.read_text(encoding="utf-8").splitlines()), encoding="utf-8")
        run.main(["dev", "--runs", str(runs), "--config", str(quick_config), "--out", str(tmp_path / name)])
        out[name] = json.loads((tmp_path / name / "decisions.json").read_text(encoding="utf-8"))
    a, b = out["good"].pop("inputs"), out["garbage"].pop("inputs")
    assert a != b and out["good"] == out["garbage"]
    with pytest.raises(SystemExit, match="parsed_answers_test"):  # test answers replaced after the step dev
        shutil.copy(tmp_path / "good/decisions.json", tmp_path / "garbage/decisions.json")
        run.main(["test", "--runs", str(runs), "--config", str(quick_config), "--out", str(tmp_path / "garbage")])
