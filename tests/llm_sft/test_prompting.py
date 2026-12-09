"""Промпт и маска на настоящем токенизаторе Mistral (веса модели не нужны, нужен интернет или кэш HF)."""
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
    if not (ROOT / "external" / "nchellwig-dimabsa" / "helper.py").is_file():
        pytest.skip("Нет external/nchellwig-dimabsa")
    return RunConfig(external_dir=str(ROOT / "external"))


def load_tok(cfg):
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(cfg.model["repo"], revision=cfg.model["revision"],
                                 allow_patterns=["tokenizer*", "special_tokens_map.json", "config.json"])
    except Exception as e:
        pytest.skip(f"Токенизатор не скачан: {type(e).__name__}")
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
    val = val_records(only)  # потери на dev считаются, только если dev нет в обучении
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
        # Под потерями ровно ответ и </s>.
        assert tok.decode(ids[e.prompt_len:]) == P.label_text(r, 2) + "</s>"
        # Промпт при генерации тот же, что при обучении.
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
    with pytest.raises(RuntimeError, match="обрезан"):
        P.encode_example(train_records(cfg)[0], short, tok, P.load_get_prompt(cfg.helper_path))
