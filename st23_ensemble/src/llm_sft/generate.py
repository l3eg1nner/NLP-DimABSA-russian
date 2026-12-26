"""Answer generation with vLLM and a LoRA adapter. Raw texts are saved before any filtering."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import answers as ans
from .adapter_check import check_adapter, explain
from .adapter_store import fetch_adapter
from .checkpoint import store_from_env
from .config import ADAPTER_CHECK, RunConfig, check_identity, current_profile
from .data import eval_records
from .prompting import encode_prompt, load_get_prompt, load_tokenizer
from .train import log


DISK_HELP = ("Answers already written locally are not lost. Run the cell again; if Yandex Disk is unavailable for long, "
             "set in the same session use_yadisk=False")


def run_split(cfg: RunConfig, split: str, prompts: dict[str, list[int]], generate, store=None) -> int:
    """Appends the missing answers. generate(list of (id, number, seed, prompt tokens)) -> result rows."""
    rel = f"{cfg.answers_name}/{split}"
    folder = cfg.run_dir / cfg.answers_name / split
    if store is not None:
        from yadisk_store import YaDiskError
        try:
            ans.sync_from_store(folder, store, rel, log)
        except YaDiskError as e:  # starting without them would mean regenerating finished answers
            raise RuntimeError(f"Generation was not started, the list of finished answers was not received from Yandex Disk: {e}. {DISK_HELP}") from None
    done = ans.read_answers(folder)
    todo = ans.pending(list(prompts), cfg.n_samples, done)
    log(f"{split}: {len(prompts)} sentences, {len(done)} answers done, remaining {len(todo)}")
    size = cfg.gen_chunk_examples * cfg.n_samples
    for start in range(0, len(todo), size):
        t = time.time()
        chunk = [(i, k, ans.request_seed(cfg.gen_seed, split, i, k), prompts[i]) for i, k in todo[start:start + size]]
        rows = generate(chunk)
        if [(r["id"], r["sample"]) for r in rows] != [(c[0], c[1]) for c in chunk]:
            raise RuntimeError("The order of answers does not match the order of requests")
        ans.write_part(folder, rows)
        if store is not None:
            ans.upload_missing(folder, store, rel, log)
        log(f"{split}: {min(start + size, len(todo))}/{len(todo)} answers, chunk took {time.time() - t:.0f} s")
    if store is not None:
        ans.upload_missing(folder, store, rel, log)
    return len(todo)


def make_vllm_generate(cfg: RunConfig, adapter_dir):
    """Returns two functions: generate(chunk of requests) and probe(prompt, with adapter or not) for the adapter check."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    profile = current_profile(cfg)
    log(f"Starting vLLM, profile {profile.name}")
    llm = LLM(model=str(cfg.base_model_dir), tokenizer=str(cfg.base_model_dir), dtype="bfloat16",
              enable_lora=True, max_lora_rank=cfg.lora_r, max_loras=1, max_model_len=cfg.max_model_len,
              gpu_memory_utilization=profile.vllm_memory_utilization, max_num_seqs=profile.vllm_max_num_seqs,
              max_num_batched_tokens=profile.vllm_max_num_batched_tokens,  # None — vLLM default
              enforce_eager=profile.vllm_enforce_eager, enable_prefix_caching=True, seed=cfg.gen_seed,
              limit_mm_per_prompt={"image": 0})  # no images; vLLM then skips the vision part of Mistral but still loads that of Gemma
    lora = LoRARequest("adapter", 1, str(adapter_dir))

    def generate(chunk):
        params = [SamplingParams(n=1, temperature=cfg.temperature, max_tokens=cfg.max_new_tokens, seed=seed)
                  for _, _, seed, _ in chunk]
        outputs = llm.generate([{"prompt_token_ids": ids} for *_, ids in chunk], params, lora_request=lora,
                               use_tqdm=False)
        rows = []
        for (sid, sample, seed, ids), out in zip(chunk, outputs, strict=True):
            if list(out.prompt_token_ids) != ids:
                raise RuntimeError("vLLM changed the prompt tokens")
            c = out.outputs[0]
            rows.append({"id": sid, "sample": sample, "seed": seed, "text": c.text, "finish_reason": c.finish_reason,
                         "stop_reason": c.stop_reason, "n_tokens": len(c.token_ids)})
        return rows

    # One prompt per call: the batch composition is the same, so scheduling order creates no difference. The prefix cache
    # vLLM is keyed by adapter name (_gen_lora_extra_hash_keys), but here it is not read at all: otherwise the repeated run
    # of the base model would take another path and measure a different noise.
    greedy = SamplingParams(temperature=0, max_tokens=32, logprobs=20, skip_reading_prefix_cache=True)

    def probe(ids, use_adapter):
        out = llm.generate([{"prompt_token_ids": ids}], greedy, lora_request=lora if use_adapter else None, use_tqdm=False)
        c = out[0].outputs[0]
        return list(c.token_ids), [{t: p.logprob for t, p in pos.items()} for pos in c.logprobs], c.text
    return generate, probe


def verify_adapter(cfg: RunConfig, probe, prompts: list[list[int]], store=None) -> None:
    """Checks the adapter before generation and writes the result to the run files."""
    result = check_adapter(probe, prompts)
    path = cfg.run_dir / cfg.answers_name / ADAPTER_CHECK
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    if store is not None:
        try:
            store.upload_file(path, f"{cfg.answers_name}/{ADAPTER_CHECK}")
        except Exception as e:
            log(f"The result of the adapter check was not uploaded to Yandex Disk: {e}")
    text = explain(result, cfg.smoke_test)
    if not result["active"]:
        if cfg.require_adapter_effect:
            raise RuntimeError(text)
        text = "WARNING, the check failed: " + text
    log(text)


def prepare_folder(cfg: RunConfig, adapter, store) -> None:
    """Folder of answers produced with this adapter and these parameters. Foreign answers are never mixed in."""
    from yadisk_store import file_hashes
    identity = cfg.gen_identity(file_hashes(adapter / "adapter_model.safetensors")["sha256"])
    folder = cfg.run_dir / cfg.answers_name
    folder.mkdir(parents=True, exist_ok=True)
    id_file, check_file = folder / ans.IDENTITY, folder / ADAPTER_CHECK
    local = json.loads(id_file.read_text(encoding="utf-8")) if id_file.exists() else None
    remote = store.read_json(f"{cfg.answers_name}/{ans.IDENTITY}") if store is not None else None
    # Both are checked: after working with use_yadisk=False local answers and answers on Yandex Disk may come from different training runs.
    for saved, where in ((local, f"local, {folder}"), (remote, "on Yandex Disk")):
        if saved is not None:
            check_identity(saved, json.loads(json.dumps(identity)), f"Answer set {cfg.answers_name} ({where})")
    id_file.write_text(json.dumps(identity, ensure_ascii=False, indent=1), encoding="utf-8")
    if store is not None:  # identity.json is uploaded by ans.upload_missing: a Yandex Disk that rejects files is no reason to stop
        if not check_file.exists() and store.stat(f"{cfg.answers_name}/{ADAPTER_CHECK}") is not None:
            store.download_file(f"{cfg.answers_name}/{ADAPTER_CHECK}", check_file)


def main(argv=None) -> None:
    from yadisk_store import YaDiskError
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    cfg = RunConfig.load(parser.parse_args(argv).config)
    store = store_from_env(cfg, log)
    adapter = fetch_adapter(cfg, store, log)
    if adapter is None:
        raise RuntimeError("Adapter not found locally or on Yandex Disk: finish training first")
    try:
        prepare_folder(cfg, adapter, store)
    except YaDiskError as e:
        raise RuntimeError(f"Generation was not started, information on finished answers cannot be read from Yandex Disk: {e}. {DISK_HELP}") from None

    tokenizer, get_prompt = load_tokenizer(cfg.base_model_dir), load_get_prompt(cfg.helper_path)
    engine = None
    started = time.time()
    for split in cfg.eval_splits:
        prompts = {r["ID"]: encode_prompt(r, cfg, tokenizer, get_prompt) for r in eval_records(cfg, split)}
        longest = max(map(len, prompts.values()))
        if longest + 256 > cfg.max_model_len:
            raise RuntimeError(f"{split}: the prompt has {longest} tokens, fewer than 256 are left for the answer, increase max_model_len")

        def generate(chunk):
            nonlocal engine
            if engine is None:  # vLLM is not started if all answers exist
                engine, probe = make_vllm_generate(cfg, adapter)
                verify_adapter(cfg, probe, list(prompts.values())[:3], store)
            return engine(chunk)

        run_split(cfg, split, prompts, generate, store)
    log(f"Generation finished in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main(sys.argv[1:])
