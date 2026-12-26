"""Prompt and mask with the real Mistral tokenizer (no model weights needed, but internet or the cache of HF)."""
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
from llm_sft import prompting as P
from llm_sft.config import RunConfig
from llm_sft.data import eval_records, train_records, val_records
from llm_sft.train import collate

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cfg(official):
    if not (ROOT.parent / "external" / "nchellwig-dimabsa" / "helper.py").is_file():
        pytest.skip("external/nchellwig-dimabsa not found")
    return RunConfig(external_dir=str(ROOT.parent / "external"))


def load_tok(cfg):
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(cfg.model["repo"], revision=cfg.model["revision"],
                                 allow_patterns=["tokenizer*", "special_tokens_map.json", "config.json"])
    except Exception as e:
        pytest.skip(f"Tokenizer not downloaded: {type(e).__name__}")
    return P.load_tokenizer(path)


@pytest.fixture(scope="module")
def tok(cfg):
    return load_tok(cfg)


def test_train_set_size_and_outlier(cfg):
    records = train_records(cfg)
    assert len(records) == 1239 + 48
    assert "24713:3_998" not in {r["ID"] for r in records}
    only = RunConfig(external_dir=cfg.external_dir, data_mode="train_only", eval_splits=["dev", "test"])
    assert len(train_records(only)) == 1239
    val = val_records(only)  # the dev loss is computed only if dev is not used for training
    assert len(val) == 48 and not {r["ID"] for r in val} & {r["ID"] for r in train_records(only)}
    assert val_records(cfg) == []
    test_ids = {r["ID"] for r in eval_records(cfg, "test")}
    assert len(test_ids) == 630 and not test_ids & {r["ID"] for r in records}
    with pytest.raises(ValueError, match="dev"):
        RunConfig(data_mode="train_dev", eval_splits=["dev"])


def test_prompt_and_mask(cfg, tok):
    get_prompt = P.load_get_prompt(cfg.helper_path)
    records = train_records(cfg)
    examples = [P.encode_example(r, cfg, tok, get_prompt) for r in records]
    inst, end_inst = tok.convert_tokens_to_ids(["[INST]", "[/INST]"])
    for r, e in zip(records, examples):
        ids = e.input_ids
        assert ids[:2] == (tok.bos_token_id, inst) and ids.count(tok.bos_token_id) == 1
        assert ids[e.prompt_len - 1] == end_inst and ids.count(end_inst) == 1
        assert ids[-1] == tok.eos_token_id and ids.count(tok.eos_token_id) == 1
        # Exactly the answer and </s> contribute to the loss </s>.
        assert tok.decode(ids[e.prompt_len:]) == P.label_text(r, 2) + "</s>"
        # The prompt is the same in generation and in training.
        assert tuple(P.encode_prompt(r, cfg, tok, get_prompt)) == ids[:e.prompt_len]
    assert "Согласно" in tok.decode(examples[0].input_ids[:20])
    assert max(len(e.input_ids) for e in examples) == 752
    batch = collate(examples[:4], tok.pad_token_id, "cpu")
    assert int((batch["labels"] != -100).sum()) == sum(e.n_targets for e in examples[:4])
    assert ((batch["labels"] == batch["input_ids"]) | (batch["labels"] == -100)).all()
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()


def test_label_keeps_original_va_strings():
    r = {"ID": "x", "Text": "", "Triplet": [{"Aspect": "повар", "Opinion": "чудо", "VA": "7.67#7"}]}
    assert P.label_text(r, 2) == "[('повар', 'чудо', '7.67', '7')]"


def test_too_long_example_is_an_error(cfg, tok):
    short = RunConfig(external_dir=cfg.external_dir, max_seq_length=100)
    with pytest.raises(RuntimeError, match="cut off"):
        P.encode_example(train_records(cfg)[0], short, tok, P.load_get_prompt(cfg.helper_path))


@pytest.mark.parametrize("model_key, longest", [("mistral-small-3.2-24b", 929), ("gemma-3-27b", 803)])
def test_st3_prompt_mask_and_lengths(official, model_key, longest):
    """Russian ST3 (experiment 05): prompt and answer as in the authors' code, nothing is cut off, generation has room for the answer."""
    cfg = RunConfig(model_key=model_key, subtask=3, external_dir=str(ROOT.parent / "external"), data_mode="train_only",
                    eval_splits=["dev", "test"], experiment="05_st3_train_only")
    if not cfg.helper_path.is_file():
        pytest.skip("external/nchellwig-dimabsa not found")
    tok, get_prompt = load_tok(cfg), P.load_get_prompt(cfg.helper_path)
    helper = get_prompt.__globals__
    start, middle, end = P.CHAT_PARTS[cfg.model["family"]]
    records = train_records(cfg)
    assert len(records) == 1239 and "_st3_train_only_seed0" in cfg.run_name
    lengths = []
    for r in records:
        # The training text is built as in llm.py of the authors: get_dataset -> convert_label_objects_to_tuples -> str().
        labels = [{"aspect_term": q["Aspect"], "category": q["Category"], "opinion_term": q["Opinion"],
                   "valence": q["VA"].split("#")[0], "arousal": q["VA"].split("#")[1]} for q in r["Quadruplet"]]
        authors = (start + helper["get_prompt"](text=r["Text"], subtask=3, language="rus", domain="restaurant") + middle
                   + str(helper["convert_label_objects_to_tuples"](labels, subtask=3)) + end)
        assert P.prompt_text(r, cfg, get_prompt) + P.label_text(r, 3) + end == authors
        e = P.encode_example(r, cfg, tok, get_prompt)  # longer than max_seq_length is an error
        assert tok.decode(e.input_ids[e.prompt_len:]) == P.label_text(r, 3) + end
        lengths.append(len(e.input_ids))
    assert max(lengths) == longest < cfg.max_seq_length
    prompt = P.prompt_text(records[0], cfg, get_prompt)
    assert "ENTITY#ATTRIBUTE" in prompt and "STYLE_OPTIONS" in prompt and "'aspect category'" in prompt
    for split in cfg.eval_splits:  # the check in generate.py: at least 256 tokens for the answer
        assert max(len(P.encode_prompt(r, cfg, tok, get_prompt)) for r in eval_records(cfg, split)) + 256 < cfg.max_model_len


def test_smoke_on_longest_examples(cfg, tok):
    """smoke_longest: in the smoke test, the 48 longest train examples by token count; without the flag, the first 48."""
    from llm_sft.data import longest_examples
    kw = dict(external_dir=cfg.external_dir, subtask=3, data_mode="train_only", eval_splits=["dev", "test"], smoke_test=True)
    first, every = train_records(RunConfig(**kw)), train_records(RunConfig(**kw, smoke_longest=True))
    assert len(first) == 48 and len(every) == 1239 and every[:48] == first
    long_cfg = RunConfig(**kw, smoke_longest=True)
    get_prompt = P.load_get_prompt(cfg.helper_path)
    examples = [P.encode_example(r, long_cfg, tok, get_prompt) for r in every]
    chosen = longest_examples(examples, long_cfg.smoke_train_examples)
    lengths = sorted((len(e.input_ids) for e in examples), reverse=True)
    assert len(chosen) == 48 and sorted((len(e.input_ids) for e in chosen), reverse=True) == lengths[:48]
    assert max(len(e.input_ids) for e in chosen) == 929  # the longest ST3 train example for Mistral is included in the check
    order = [e.id for e in examples]
    assert [e.id for e in chosen] == sorted((e.id for e in chosen), key=order.index)  # the original order is kept
    # The flag does not change the main run: the same examples and the same training identity as without it.
    full = dict(kw, smoke_test=False)
    assert train_records(RunConfig(**full, smoke_longest=True)) == train_records(RunConfig(**full))
    assert RunConfig(**full, smoke_longest=True).train_identity() == RunConfig(**full).train_identity()
    assert long_cfg.train_identity()["smoke_longest"] is True and "smoke_longest" not in RunConfig(**kw).train_identity()
