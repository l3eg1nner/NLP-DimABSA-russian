"""Генерация ответов через vLLM с адаптером LoRA. Сохраняются сырые тексты до любой фильтрации."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import answers as ans
from .adapter_check import check_adapter, explain
from .checkpoint import check_identity, store_from_env
from .config import ADAPTER_CHECK, RunConfig, current_profile
from .data import eval_records
from .prompting import encode_prompt, load_get_prompt, load_tokenizer
from .train import fetch_adapter, log


DISK_HELP = ("Уже записанные локально ответы не потеряны. Выполните ячейку ещё раз; если Диск недоступен надолго, "
             "в этом же сеансе поставьте use_yadisk=False")


def upload_missing(folder, store, rel: str) -> None:
    """Загружает порции, которых на Диске нет или которые загрузились не целиком. Сбой Диска генерацию не останавливает."""
    try:
        remote = {i["name"]: i for i in store.listdir(rel)}
        for path in ans.part_paths(folder):
            if not store.has_same_file(remote.get(path.name), path):
                store.upload_file(path, f"{rel}/{path.name}")
    except Exception as e:
        log(f"ВНИМАНИЕ: ответы не загружены на Диск ({e}). Локально они сохранены в {folder}, при обрыве сеанса пропадут. "
            "Повторный запуск ячейки только догрузит их")


def run_split(cfg: RunConfig, split: str, prompts: dict[str, list[int]], generate, store=None) -> int:
    """Дописывает недостающие ответы. generate(список (id, номер, сид, токены промпта)) -> строки результата."""
    rel = f"{cfg.answers_name}/{split}"
    folder = cfg.run_dir / cfg.answers_name / split
    if store is not None:
        from yadisk_store import YaDiskError
        try:
            ans.sync_from_store(folder, store, rel, log)
        except YaDiskError as e:  # начать без них значило бы пересчитать готовые ответы
            raise RuntimeError(f"Генерация не начата, список готовых ответов с Диска не получен: {e}. {DISK_HELP}") from None
    done = ans.read_answers(folder)
    todo = ans.pending(list(prompts), cfg.n_samples, done)
    log(f"{split}: предложений {len(prompts)}, ответов готово {len(done)}, осталось {len(todo)}")
    size = cfg.gen_chunk_examples * cfg.n_samples
    for start in range(0, len(todo), size):
        t = time.time()
        chunk = [(i, k, ans.request_seed(cfg.gen_seed, split, i, k), prompts[i]) for i, k in todo[start:start + size]]
        rows = generate(chunk)
        if [(r["id"], r["sample"]) for r in rows] != [(c[0], c[1]) for c in chunk]:
            raise RuntimeError("Порядок ответов не совпал с порядком запросов")
        ans.write_part(folder, rows)
        if store is not None:
            upload_missing(folder, store, rel)
        log(f"{split}: {min(start + size, len(todo))}/{len(todo)} ответов, порция за {time.time() - t:.0f} с")
    if store is not None:
        upload_missing(folder, store, rel)
    return len(todo)


def make_vllm_generate(cfg: RunConfig, adapter_dir):
    """Возвращает две функции: generate(порция запросов) и probe(промпт, с адаптером ли) для проверки адаптера."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    profile = current_profile()
    log(f"Запуск vLLM, профиль {profile.name}")
    llm = LLM(model=str(cfg.base_model_dir), tokenizer=str(cfg.base_model_dir), dtype="bfloat16",
              enable_lora=True, max_lora_rank=cfg.lora_r, max_loras=1, max_model_len=cfg.max_model_len,
              gpu_memory_utilization=profile.vllm_memory_utilization, max_num_seqs=profile.vllm_max_num_seqs,
              enforce_eager=profile.vllm_enforce_eager, enable_prefix_caching=True, seed=cfg.gen_seed,
              limit_mm_per_prompt={"image": 0})  # картинок нет, vLLM не загружает зрительную часть
    lora = LoRARequest("adapter", 1, str(adapter_dir))

    def generate(chunk):
        params = [SamplingParams(n=1, temperature=cfg.temperature, max_tokens=cfg.max_new_tokens, seed=seed)
                  for _, _, seed, _ in chunk]
        outputs = llm.generate([{"prompt_token_ids": ids} for *_, ids in chunk], params, lora_request=lora,
                               use_tqdm=False)
        rows = []
        for (sid, sample, seed, ids), out in zip(chunk, outputs, strict=True):
            if list(out.prompt_token_ids) != ids:
                raise RuntimeError("vLLM изменил токены промпта")
            c = out.outputs[0]
            rows.append({"id": sid, "sample": sample, "seed": seed, "text": c.text, "finish_reason": c.finish_reason,
                         "stop_reason": c.stop_reason, "n_tokens": len(c.token_ids)})
        return rows

    # По одному промпту за вызов: состав батча одинаковый, и разницу не создаёт порядок планирования. Кэш префиксов
    # vLLM делит по имени адаптера (_gen_lora_extra_hash_keys), но здесь он ещё и не читается: иначе повторный расчёт
    # базовой модели шёл бы другим путём и мерил не тот шум.
    greedy = SamplingParams(temperature=0, max_tokens=32, logprobs=20, skip_reading_prefix_cache=True)

    def probe(ids, use_adapter):
        out = llm.generate([{"prompt_token_ids": ids}], greedy, lora_request=lora if use_adapter else None, use_tqdm=False)
        c = out[0].outputs[0]
        return list(c.token_ids), [{t: p.logprob for t, p in pos.items()} for pos in c.logprobs], c.text
    return generate, probe


def verify_adapter(cfg: RunConfig, probe, prompts: list[list[int]], store=None) -> None:
    """Проверяет адаптер до генерации и записывает результат в файлы запуска."""
    result = check_adapter(probe, prompts)
    path = cfg.run_dir / cfg.answers_name / ADAPTER_CHECK
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    if store is not None:
        try:
            store.upload_file(path, f"{cfg.answers_name}/{ADAPTER_CHECK}")
        except Exception as e:
            log(f"Результат проверки адаптера не загружен на Диск: {e}")
    text = explain(result, cfg.smoke_test)
    if not result["active"]:
        if cfg.require_adapter_effect:
            raise RuntimeError(text)
        text = "ВНИМАНИЕ, проверка не пройдена: " + text
    log(text)


def prepare_folder(cfg: RunConfig, adapter, store) -> None:
    """Папка ответов, полученных этим адаптером и этими параметрами. Чужие ответы сюда не подмешиваются."""
    from yadisk_store import file_hashes
    identity = cfg.gen_identity(file_hashes(adapter / "adapter_model.safetensors")["sha256"])
    folder = cfg.run_dir / cfg.answers_name
    folder.mkdir(parents=True, exist_ok=True)
    id_file, check_file = folder / "identity.json", folder / ADAPTER_CHECK
    local = json.loads(id_file.read_text(encoding="utf-8")) if id_file.exists() else None
    remote = store.read_json(f"{cfg.answers_name}/identity.json") if store is not None else None
    # Сверяем обе: после работы с use_yadisk=False локальные ответы и ответы на Диске могут быть от разных обучений.
    for saved, where in ((local, f"локально, {folder}"), (remote, "на Яндекс Диске")):
        if saved is not None:
            check_identity(saved, json.loads(json.dumps(identity)), f"Набор ответов {cfg.answers_name} ({where})")
    id_file.write_text(json.dumps(identity, ensure_ascii=False, indent=1), encoding="utf-8")
    if store is not None:
        if remote is None:
            store.upload_file(id_file, f"{cfg.answers_name}/identity.json")
        if not check_file.exists() and store.stat(f"{cfg.answers_name}/{ADAPTER_CHECK}") is not None:
            store.download_file(f"{cfg.answers_name}/{ADAPTER_CHECK}", check_file)


def main(argv=None) -> None:
    from yadisk_store import YaDiskError
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    cfg = RunConfig.load(parser.parse_args(argv).config)
    store = store_from_env(cfg, log)
    adapter = fetch_adapter(cfg, store)
    if adapter is None:
        raise RuntimeError("Адаптер не найден ни локально, ни на Диске: сначала закончите обучение")
    try:
        prepare_folder(cfg, adapter, store)
    except YaDiskError as e:
        raise RuntimeError(f"Генерация не начата, Диск не отвечает: {e}. {DISK_HELP}") from None

    tokenizer, get_prompt = load_tokenizer(cfg.base_model_dir), load_get_prompt(cfg.helper_path)
    engine = None
    started = time.time()
    for split in cfg.eval_splits:
        prompts = {r["ID"]: encode_prompt(r, cfg, tokenizer, get_prompt) for r in eval_records(cfg, split)}
        longest = max(map(len, prompts.values()))
        if longest + 256 > cfg.max_model_len:
            raise RuntimeError(f"{split}: промпт {longest} токенов, на ответ остаётся меньше 256, увеличьте max_model_len")

        def generate(chunk):
            nonlocal engine
            if engine is None:  # если все ответы уже есть, vLLM не запускаем
                engine, probe = make_vllm_generate(cfg, adapter)
                verify_adapter(cfg, probe, list(prompts.values())[:3], store)
            return engine(chunk)

        run_split(cfg, split, prompts, generate, store)
    log(f"Генерация закончена за {(time.time() - started) / 60:.1f} мин")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main(sys.argv[1:])
