"""Prompt, chat template and training examples with a loss mask that covers only the answer.

The prompt text is taken from helper.py of the authors at a pinned commit: their repository has no licence,
so the prompt is not copied here.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .config import HELPER_SHA256

# Dialogue markers as in llm.py of the authors: (before the prompt, between prompt and answer, after the answer).
CHAT_PARTS = {
    "mistral": ("[INST] ", " [/INST]", "</s>"),
    "gemma": ("<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n", "<end_of_turn>"),
}


def load_get_prompt(helper_path):
    """The authors' get_prompt function. The file hash is checked before execution."""
    path = Path(helper_path).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != HELPER_SHA256:
        raise RuntimeError(f"{path}: wrong version of helper.py")
    spec = importlib.util.spec_from_file_location("nchellwig_helper", path)
    module = importlib.util.module_from_spec(spec)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:  # on import helper.py creates logs.txt in the current folder
        os.chdir(tmp)
        try:
            spec.loader.exec_module(module)
        finally:
            os.chdir(cwd)
    return module.get_prompt


def load_tokenizer(model_dir):
    """The same tokenizer for training and generation.

    transformers warns about the Mistral tokenizer regex (fix_mistral_regex). The fix is not applied:
    the authors trained and generated without it.
    """
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model_dir))


def label_text(record: dict, subtask: int) -> str:
    """Target answer: str() of a list of tuples. VA stay strings from the file, without rounding, as in the authors' code."""
    items = record.get("Quadruplet", record.get("Triplet"))
    if items is None:
        raise KeyError(f"{record['ID']}: no annotation")
    out = []
    for q in items:
        v, a = q["VA"].split("#")
        keys = (q["Aspect"], q["Opinion"]) if subtask == 2 else (q["Aspect"], q["Category"], q["Opinion"])
        out.append((*keys, v, a))
    return str(out)


@dataclass(frozen=True)
class Example:
    id: str
    input_ids: tuple
    prompt_len: int  # tokens from this position on contribute to the loss

    @property
    def n_targets(self) -> int:
        return len(self.input_ids) - self.prompt_len


def prompt_text(record: dict, cfg, get_prompt) -> str:
    start, middle, _ = CHAT_PARTS[cfg.model["family"]]
    return start + get_prompt(text=record["Text"], subtask=cfg.subtask, language=cfg.lang,
                              domain=cfg.domain) + middle


def encode_prompt(record: dict, cfg, tokenizer, get_prompt) -> list[int]:
    """BOS is added by the tokenizer itself exactly once: the same in training and in the authors' use of vLLM."""
    ids = list(tokenizer(prompt_text(record, cfg, get_prompt)).input_ids)
    if ids[0] != tokenizer.bos_token_id or tokenizer.bos_token_id in ids[1:]:
        raise RuntimeError("Exactly one BOS is expected at the start of the prompt")
    return ids


def encode_example(record: dict, cfg, tokenizer, get_prompt) -> Example:
    prompt = encode_prompt(record, cfg, tokenizer, get_prompt)
    full = prompt_text(record, cfg, get_prompt) + label_text(record, cfg.subtask) + CHAT_PARTS[cfg.model["family"]][2]
    ids = list(tokenizer(full).input_ids)
    if ids[: len(prompt)] != prompt:
        raise RuntimeError(f"{record['ID']}: prompt tokens change when the answer follows the prompt")
    if len(ids) > cfg.max_seq_length:
        raise RuntimeError(f"{record['ID']}: {len(ids)} tokens with max_seq_length={cfg.max_seq_length}, "
                           "the end of the answer would be cut off")
    return Example(record["ID"], tuple(ids), len(prompt))
