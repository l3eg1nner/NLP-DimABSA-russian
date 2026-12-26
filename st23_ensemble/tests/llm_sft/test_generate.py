"""Resumption of generation and the final scoring with a fake model instead of vLLM."""
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("torch")
from llm_sft import answers as ans
from llm_sft import finalize, generate
from llm_sft.config import RunConfig, select_profile
from llm_sft.data import eval_records
from llm_sft.prompting import label_text

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def cfg(tmp_path, official):
    return RunConfig(external_dir=str(ROOT.parent / "external"), work_dir=str(tmp_path / "runs"), gen_chunk_examples=64)


def fake_model(texts, calls, fail_after=None):
    def run(chunk):
        if fail_after is not None and len(calls) >= fail_after:
            raise ConnectionError("the session broke")
        calls.append(len(chunk))
        return [{"id": i, "sample": k, "seed": seed, "text": texts[i], "finish_reason": "stop", "stop_reason": None,
                 "n_tokens": 5} for i, k, seed, _ in chunk]
    return run


def test_seeds_are_unique_and_depend_on_gen_seed():
    seeds = {ans.request_seed(g, "test", str(i), k) for g in range(2) for i in range(630) for k in range(15)}
    assert len(seeds) == 2 * 630 * 15 and max(seeds) < 2 ** 63
    assert ans.request_seed(0, "test", "1", 3) == ans.request_seed(0, "test", "1", 3)


def test_interrupted_generation_continues_from_disk(cfg, store, disk):
    store.part_bytes = 10 ** 7
    gold = eval_records(cfg, "test")
    prompts, texts = {r["ID"]: [1, 2] for r in gold}, {r["ID"]: label_text(r, 2) for r in gold}
    calls = []
    with pytest.raises(ConnectionError):
        generate.run_split(cfg, "test", prompts, fake_model(texts, calls, fail_after=3), store)
    shutil.rmtree(cfg.run_dir)
    generate.run_split(cfg, "test", prompts, fake_model(texts, calls), store)
    assert sum(calls) == 630 * 15  # no answer is counted twice
    assert generate.run_split(cfg, "test", prompts, None, store) == 0
    cfg.n_samples = 16  # answers can be added, the old ones stay
    assert generate.run_split(cfg, "test", prompts, fake_model(texts, calls), store) == 630
    cfg.n_samples = 15
    # The answers equal gold, so the score is close to 1 (test has repeated pairs or differences in case).
    cfg_path = cfg.run_dir / "config.json"
    cfg.save(cfg_path)
    pytest.importorskip("scipy")
    finalize.main([str(cfg_path)])
    out = cfg.run_dir / "results_genseed0"
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["splits"]["test"]["official"]["cF1"] > 0.99 and m["published_test_cf1"] == 0.5745
    assert len((out / "raw_answers_test.jsonl").read_text(encoding="utf-8").splitlines()) == 630 * 15


@pytest.mark.parametrize("good, expected", [(7, 0), (8, 1)])
def test_majority_counts_empty_answers_and_case(cfg, monkeypatch, good, expected):
    """8 votes out of 15 while seven answers are empty, unparsed or written in another case."""
    cfg.smoke_test = True
    cfg.smoke_eval_examples = 1
    gold = eval_records(cfg, "test")
    a, o = gold[0]["Triplet"][0]["Aspect"], gold[0]["Triplet"][0]["Opinion"]
    junk = ["", "garbage", str([(a.upper(), o.upper(), "7.00", "6.00")])]
    rows = [{"id": gold[0]["ID"], "sample": k, "seed": k, "finish_reason": "stop",
             "text": str([(a, o, "7.00", "6.00")]) if k < good else junk[k % 3]} for k in range(15)]
    ans.write_part(cfg.run_dir / cfg.answers_name / "test", rows)
    monkeypatch.setattr(finalize, "score", lambda *args: {"cF1": 0.0})
    assert finalize.evaluate_split(cfg, "test", cfg.run_dir / "r")["predicted_tuples"] == expected


def test_votes_of_first_15_and_all_30(cfg, monkeypatch):
    """The first 15 answers with threshold 8 and all 30 with threshold 16. The number for 15 does not depend on the other answers."""
    cfg.smoke_test, cfg.smoke_eval_examples, cfg.n_samples = True, 1, 30
    gold = eval_records(cfg, "test")
    a, o = gold[0]["Triplet"][0]["Aspect"], gold[0]["Triplet"][0]["Opinion"]
    early, late = (a, o, "7.00", "6.00"), (o, a, "5.00", "5.00")  # first pair: 8 votes, second: 15
    rows = [{"id": gold[0]["ID"], "sample": k, "seed": k, "finish_reason": "stop",
             "text": str([early] * (k < 8) + [late] * (k >= 15))} for k in range(30)]
    ans.write_part(cfg.run_dir / cfg.answers_name / "test", rows)
    monkeypatch.setattr(finalize, "score", lambda records, *args: {"cF1": float(len(records[0]["Triplet"]))})
    d = finalize.evaluate_split(cfg, "test", cfg.run_dir / "r")
    assert {k: (v["threshold"], v["predicted_tuples"]) for k, v in d["by_votes"].items()} == {"15": (8, 1), "30": (16, 0)}
    assert d["official"] == {"cF1": 1.0} and d["predicted_tuples"] == 1  # the main numbers use the first 15, as in experiment 02
    assert {p.name for p in (cfg.run_dir / "r").iterdir()} == {
        "raw_answers_test.jsonl", "parsed_answers_test.jsonl", "predictions_test.jsonl", "predictions_test_n30.jsonl"}
    assert len((cfg.run_dir / "r" / "raw_answers_test.jsonl").read_text(encoding="utf-8").splitlines()) == 30
    assert (RunConfig().vote_sizes, RunConfig(n_samples=30).vote_sizes, RunConfig(n_samples=30, smoke_test=True).vote_sizes) \
        == ([15], [15, 30], [3])


def test_missing_answers_are_an_error(cfg):
    gold = eval_records(cfg, "test")[:2]
    ans.write_part(cfg.run_dir / cfg.answers_name / "test",
                   [{"id": gold[0]["ID"], "sample": 0, "seed": 1, "text": "[]", "finish_reason": "stop"}])
    with pytest.raises(RuntimeError, match="missing"):
        finalize.evaluate_split(cfg, "test", cfg.run_dir / "r")


def test_profiles():
    assert select_profile("NVIDIA RTX PRO 6000 Blackwell Server Edition", 95.6).physical_batch == 8
    assert select_profile("NVIDIA A100-SXM4-80GB", 80.0).name == "80gb"
    assert select_profile("NVIDIA A100-SXM4-40GB", 40.0).name == "40gb"
    assert select_profile("NVIDIA L4", 22.49).name == "24gb"
    for name, mem in (("Tesla T4", 15.0), ("Tesla V100-SXM2-16GB", 16.0)):
        with pytest.raises(RuntimeError, match="not supported"):
            select_profile(name, mem)
