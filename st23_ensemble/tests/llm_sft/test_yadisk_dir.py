import pytest

from llm_sft.config import RunConfig


def test_default_remote_root():
    cfg = RunConfig()
    assert cfg.yadisk_dir == "nlp-project-DimABSA"
    assert cfg.remote_root == f"nlp-project-DimABSA/{cfg.experiment}/{cfg.run_name}"


def test_nested_dir_with_cyrillic_and_space():
    cfg = RunConfig(yadisk_dir="Мои проекты/DimABSA 2026")
    assert cfg.remote_root.startswith("Мои проекты/DimABSA 2026/02_reproduce_mistral_st2/")


@pytest.mark.parametrize("raw", ["/a/b/", " a/b ", "disk:/a/b", "disk:/ /a/b/ ", "//a/b//"])
def test_normalization(raw):
    assert RunConfig(yadisk_dir=raw).yadisk_dir == "a/b"


@pytest.mark.parametrize("raw", ["", "   ", "/", "disk:/", "a/../b", "..", "a\\b"])
def test_bad_values(raw):
    with pytest.raises(ValueError, match="yadisk_dir"):
        RunConfig(yadisk_dir=raw)


def test_not_in_identity():
    a, b = RunConfig(), RunConfig(yadisk_dir="other")
    assert a.train_identity() == b.train_identity()
    assert a.gen_identity("x") == b.gen_identity("x")


def test_smoke_and_full_differ():
    assert RunConfig().remote_root != RunConfig(smoke_test=True).remote_root


def test_save_load_roundtrip(tmp_path):
    cfg = RunConfig(yadisk_dir="/x y/z/")
    cfg.save(tmp_path / "c.json")
    assert RunConfig.load(tmp_path / "c.json").remote_root == cfg.remote_root
