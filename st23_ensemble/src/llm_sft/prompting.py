"""Промпт, шаблон чата и обучающие примеры с маской «потери только на ответе».

Текст промпта берётся из helper.py авторов на закреплённом коммите: лицензии у их репозитория нет,
поэтому к себе мы его не копируем.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .config import HELPER_SHA256

# Метки диалога, как в llm.py авторов: (до промпта, между промптом и ответом, после ответа).
CHAT_PARTS = {
    "mistral": ("[INST] ", " [/INST]", "</s>"),
    "gemma": ("<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n", "<end_of_turn>"),
}


def load_get_prompt(helper_path):
    """Функция get_prompt авторов. Файл проверяется по хэшу до выполнения."""
    path = Path(helper_path).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != HELPER_SHA256:
        raise RuntimeError(f"{path}: не та версия helper.py")
    spec = importlib.util.spec_from_file_location("nchellwig_helper", path)
    module = importlib.util.module_from_spec(spec)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:  # при импорте helper.py создаёт logs.txt в текущей папке
        os.chdir(tmp)
        try:
            spec.loader.exec_module(module)
        finally:
            os.chdir(cwd)
    return module.get_prompt


def load_tokenizer(model_dir):
    """Один и тот же токенизатор для обучения и генерации.

    transformers предупреждает о regex токенизатора Mistral (fix_mistral_regex). Исправление не включаем:
    авторы обучали и генерировали без него.
    """
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model_dir))


def label_text(record: dict, subtask: int) -> str:
    """Ответ модели: str() от списка кортежей. VA остаются строками из файла, без округления, как у авторов."""
    items = record.get("Quadruplet", record.get("Triplet"))
    if items is None:
        raise KeyError(f"{record['ID']}: нет разметки")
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
    prompt_len: int  # токены с этого номера участвуют в функции потерь

    @property
    def n_targets(self) -> int:
        return len(self.input_ids) - self.prompt_len


def prompt_text(record: dict, cfg, get_prompt) -> str:
    start, middle, _ = CHAT_PARTS[cfg.model["family"]]
    return start + get_prompt(text=record["Text"], subtask=cfg.subtask, language=cfg.lang,
                              domain=cfg.domain) + middle


def encode_prompt(record: dict, cfg, tokenizer, get_prompt) -> list[int]:
    """BOS добавляет сам токенизатор, ровно один раз: так же при обучении и у авторов в vLLM."""
    ids = list(tokenizer(prompt_text(record, cfg, get_prompt)).input_ids)
    if ids[0] != tokenizer.bos_token_id or tokenizer.bos_token_id in ids[1:]:
        raise RuntimeError("Ожидался один BOS в начале промпта")
    return ids


def encode_example(record: dict, cfg, tokenizer, get_prompt) -> Example:
    prompt = encode_prompt(record, cfg, tokenizer, get_prompt)
    full = prompt_text(record, cfg, get_prompt) + label_text(record, cfg.subtask) + CHAT_PARTS[cfg.model["family"]][2]
    ids = list(tokenizer(full).input_ids)
    if ids[: len(prompt)] != prompt:
        raise RuntimeError(f"{record['ID']}: токены промпта меняются, когда за ним идёт ответ")
    if len(ids) > cfg.max_seq_length:
        raise RuntimeError(f"{record['ID']}: {len(ids)} токенов при max_seq_length={cfg.max_seq_length}, "
                           "конец ответа был бы обрезан")
    return Example(record["ID"], tuple(ids), len(prompt))
