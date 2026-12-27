"""Failures of Yandex Disk and of processes: what is lost, what continues and what the user sees."""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from fake_yadisk import TOKEN
from llm_sft import adapter_check, generate, runner, supervise
from llm_sft import answers as ans
from llm_sft import checkpoint as ckpt
from llm_sft import train as T
from llm_sft.config import ADAPTER_CHECK, PROFILES, RunConfig
from test_train_resume import config, examples, run, tiny_model, with_lora_b  # noqa: F401
from yadisk_store import YaDiskError

PREFIX = "DimABSA/exp/run/"


def fake_checkpoint(root, step):
    path = root / f"step-{step:06d}"
    path.mkdir(parents=True)
    (path / "trainable.safetensors").write_bytes(bytes([step % 256]) * 2500)
    (path / "state.json").write_text("{}")
    return path


def remote_steps(disk):
    start = PREFIX + "checkpoints/"
    return {d[len(start):] for d in disk.dirs if d.startswith(start)}


# ---------- Resuming from Yandex Disk ----------
def test_complete_remote_checkpoint_that_fails_to_download_stops_training(tmp_path, disk, store):
    store.retries = 2
    for step in (100, 200):
        store.upload_bundle(fake_checkpoint(tmp_path / "up", step), f"checkpoints/step-{step:06d}")
    fake_checkpoint(tmp_path / "local", 50)
    disk.fail_times("GET /v1/disk/resources/download", "step-000200/trainable", "503", 99)
    with pytest.raises(RuntimeError, match="step-000200 is on Yandex Disk.*Run the cell again"):
        ckpt.fetch_latest(tmp_path / "local", store)
    disk.faults.clear()
    assert ckpt.fetch_latest(tmp_path / "local", store).name == "step-000200"  # retry after a failure


def test_listing_failure_is_not_an_empty_disk(tmp_path, disk, store, monkeypatch):
    store.retries = 2
    store.upload_bundle(fake_checkpoint(tmp_path / "up", 7), "checkpoints/step-000007")
    disk.fail_times("GET /v1/disk/resources", "checkpoints", "503", 2)
    with pytest.raises(RuntimeError, match="list of checkpoints.*again"):
        ckpt.fetch_latest(tmp_path / "local", store)
    # A 200 response without the folder content is also an error, not "no checkpoints"».
    monkeypatch.setattr(store, "_api", lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: {"type": "dir"}))
    with pytest.raises(RuntimeError, match="unclear response"):
        ckpt.fetch_latest(tmp_path / "local", store)


# ---------- Background upload ----------
@pytest.fixture
def slow(disk, store, monkeypatch):
    """Uploads wait for permission: gate.set() releases them. started: which checkpoints began to upload."""
    gate, started, original = threading.Event(), [], store.upload_bundle

    def upload(path, rel, meta=None):
        started.append(rel.rsplit("/")[-1])
        while not gate.wait(0.01):
            store._check_cancel()
        return original(path, rel, meta)
    monkeypatch.setattr(store, "upload_bundle", upload)
    return SimpleNamespace(gate=gate, started=started)


def wait_for(condition, seconds=10):
    deadline = time.time() + seconds
    while not condition():
        assert time.time() < deadline, "timed out"
        time.sleep(0.01)


def test_slow_disk_does_not_block_and_skips_intermediate(tmp_path, disk, store, slow):
    logs = []
    up = ckpt.CheckpointUploader(tmp_path, store, logs.append)
    timer = threading.Timer(5, slow.gate.set)  # a blocking submit would wait for the upload here
    timer.start()
    t = time.time()
    up.submit(fake_checkpoint(tmp_path, 1))
    wait_for(lambda: slow.started)
    for step in (2, 3, 4):
        up.submit(fake_checkpoint(tmp_path, step))
    assert time.time() - t < 3
    # The checkpoint being uploaded and the queued one are intact, the intermediate ones are deleted.
    assert {p.name for p in tmp_path.iterdir()} == {"step-000001", "step-000004"}
    timer.cancel()
    slow.gate.set()
    assert up.wait(20) and up.last_error is None
    assert slow.started == ["step-000001", "step-000004"]
    assert remote_steps(disk) == {"step-000004"} and store.bundle_manifest("checkpoints/step-000004")
    assert {p.name for p in tmp_path.iterdir()} == {"step-000004"}


def test_finished_training_does_not_wait_for_checkpoints(examples, tmp_path, disk, store, slow):  # noqa: F811
    store.part_bytes = 20000
    timer = threading.Timer(15, slow.gate.set)
    timer.start()
    res, _ = run(config(checkpoint_every_steps=2), examples, tmp_path, 4, store=store)
    assert res["step"] == 9 and not slow.gate.is_set()
    assert res["uploader"].wait(5) and not slow.gate.is_set()  # the upload is interrupted, not finished
    timer.cancel()


def test_cancel_interrupts_transfer_and_keeps_old_checkpoint(tmp_path, disk, store):
    up = ckpt.CheckpointUploader(tmp_path, store, lambda m: None)
    up.submit(fake_checkpoint(tmp_path, 1))
    up.wait()
    store.backoff, store.retries = 30, 6  # cancellation must also interrupt the pause between retries
    disk.fail_times("PUT", "step-000002/trainable", "drop", 99)
    up.submit(fake_checkpoint(tmp_path, 2))
    wait_for(lambda: PREFIX + "checkpoints/step-000002" in disk.dirs)
    up.cancel()
    assert up.wait(5)
    assert store.bundle_manifest("checkpoints/step-000001") and store.bundle_manifest("checkpoints/step-000002") is None
    up.drop_incomplete()  # frees space for the adapter
    assert remote_steps(disk) == {"step-000001"}


def test_failed_delete_is_not_a_failed_upload(tmp_path, disk, store):
    logs, store.retries = [], 2
    up = ckpt.CheckpointUploader(tmp_path, store, logs.append)
    up.submit(fake_checkpoint(tmp_path, 1))
    up.wait()
    disk.fail_times("DELETE /v1/disk/resources", "step-000001", "503", 2)
    up.submit(fake_checkpoint(tmp_path, 2))
    up.wait()
    assert up.last_error is None and not any("was not uploaded" in m for m in logs)
    assert any("step-000002 uploaded" in m for m in logs) and any("was not deleted from Yandex Disk" in m for m in logs)
    up.submit(fake_checkpoint(tmp_path, 3))  # the next upload removes both old ones
    up.wait()
    assert remote_steps(disk) == {"step-000003"}


def test_nan_message_tells_if_checkpoint_exists(examples, tmp_path, monkeypatch):  # noqa: F811
    original, calls = T.backward_batch, []

    def nan_at(n):
        calls.clear()
        monkeypatch.setattr(T, "backward_batch", lambda *a, **k: calls.append(1) or (
            float("nan") if len(calls) == n else original(*a, **k)))
    nan_at(1)
    with pytest.raises(RuntimeError, match="No checkpoints yet"):
        run(config(checkpoint_every_steps=2), examples, tmp_path / "a", 4)
    nan_at(4)
    with pytest.raises(RuntimeError, match="checkpoint: step-000002"):
        run(config(checkpoint_every_steps=2), examples, tmp_path / "b", 4)


# ---------- Adapter ----------
def test_rerun_after_adapter_upload_removes_checkpoints(tmp_path, disk, store, monkeypatch):
    """The session broke between the upload of the adapter and the deletion of the checkpoints."""
    cfg = config(work_dir=str(tmp_path))
    T.save_adapter(with_lora_b(tiny_model(cfg)), cfg.run_dir / "adapter", cfg, {"identity": cfg.train_identity()})
    store.part_bytes = 10 ** 6
    store.upload_bundle(cfg.run_dir / "adapter", "adapter")
    store.upload_bundle(fake_checkpoint(cfg.run_dir / "checkpoints", 8), "checkpoints/step-000008")
    cfg.save(tmp_path / "config.json")
    monkeypatch.setattr(ckpt, "store_from_env", lambda c, log: store)
    T.main([str(tmp_path / "config.json")])
    assert not [f for f in disk.files if "/checkpoints/" in f] and not (cfg.run_dir / "checkpoints").exists()
    assert store.bundle_manifest("adapter") is not None


def test_unreachable_remote_adapter_does_not_restart_training(tmp_path, disk, store):
    cfg = config(work_dir=str(tmp_path / "runs"))
    store.retries = 2
    store.upload_bundle(fake_checkpoint(tmp_path, 1), "adapter")
    disk.fail_times("GET /v1/disk/resources", "adapter", "503", 99)
    with pytest.raises(RuntimeError, match="the trained adapter.*again"):
        T.fetch_adapter(cfg, store)


@pytest.fixture
def two_trainings(tmp_path, disk, store, monkeypatch):
    """Two trainings of one run: make(session, weights) creates a local folder, train and prepare work with Yandex Disk."""
    store.part_bytes = 10 ** 6
    monkeypatch.setattr(ckpt, "store_from_env", lambda c, log: store)

    def make(session, weights):
        cfg = RunConfig(work_dir=str(tmp_path / session), n_samples=2, gen_chunk_examples=2)
        adapter = cfg.run_dir / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_model.safetensors").write_text(weights)
        (adapter / "train_meta.json").write_text(json.dumps({"identity": cfg.train_identity()}))
        cfg.save(cfg.run_dir / "config.json")
        return cfg, adapter
    return SimpleNamespace(make=make, train=lambda cfg: T.main([str(cfg.run_dir / "config.json")]))


def test_other_adapter_on_disk_is_not_overwritten(two_trainings, disk):
    cfg, _ = two_trainings.make("s1", "A1")
    two_trainings.train(cfg)
    two_trainings.train(cfg)  # the same adapter: a repeat passes
    before = dict(disk.files)
    cfg, _ = two_trainings.make("s2", "A2")  # trained with use_yadisk=False, then Yandex Disk was switched on again
    fake_checkpoint(cfg.run_dir / "checkpoints", 8)
    with pytest.raises(RuntimeError, match="already holds another adapter.*Nothing was overwritten.*rename"):
        two_trainings.train(cfg)
    assert disk.files == before and (cfg.run_dir / "checkpoints" / "step-000008").exists()


def test_answers_of_two_adapters_are_not_mixed(two_trainings, disk, store):
    cfg, adapter = two_trainings.make("s1", "A1")
    generate.prepare_folder(cfg, adapter, store)
    generate.run_split(cfg, "test", {"1": [1]}, answer_rows([]), store)
    assert f"{PREFIX}{cfg.answers_name}/{ans.IDENTITY}" in disk.files  # sent before the first chunk of answers
    generate.prepare_folder(cfg, adapter, store)
    before = dict(disk.files)
    cfg, adapter = two_trainings.make("s2", "A2")
    generate.prepare_folder(cfg, adapter, None)  # local answers of the second training have been started
    with pytest.raises(RuntimeError, match="on Yandex Disk.*adapter_sha256"):
        generate.prepare_folder(cfg, adapter, store)
    assert disk.files == before
    (adapter / "adapter_model.safetensors").write_text("A1")  # now the local answers are foreign and those on Yandex Disk are our own
    with pytest.raises(RuntimeError, match="local.*adapter_sha256"):
        generate.prepare_folder(cfg, adapter, store)


def adapter_tensors(prefix="base_model.model.model.language_model.", layers=2, b=0.01):
    return {f"{prefix}layers.{i}.{'self_attn' if leaf[0] in 'qkvo' and leaf != 'o' else 'mlp'}.{leaf}.lora_{part}.weight":
            torch.full((2, 2), 1.0 if part == "A" else b) for i in range(layers) for leaf in T.LORA_LEAVES for part in "AB"}


def test_adapter_file_checks():
    assert T.check_adapter_weights(adapter_tensors(), 2)["modules"] == 14
    with pytest.raises(RuntimeError, match="base model"):  # names of the text model without the wrapper
        T.check_adapter_weights(adapter_tensors("base_model.model.model."), 2)
    with pytest.raises(RuntimeError, match="28 tensors instead of 42"):
        T.check_adapter_weights(adapter_tensors(), 3)
    with pytest.raises(RuntimeError, match="All lora_B are zero"):
        T.check_adapter_weights(adapter_tensors(b=0.0), 2)
    with pytest.raises(RuntimeError, match="NaN"):
        T.check_adapter_weights(adapter_tensors(b=float("nan")), 2)


def test_untrained_adapter_is_not_saved(tmp_path):
    cfg = config()
    with pytest.raises(RuntimeError, match="All lora_B are zero"):
        T.save_adapter(tiny_model(cfg), tmp_path / "adapter", cfg, {"identity": cfg.train_identity()})
    assert not (tmp_path / "adapter").exists()


def fake_probe(effect, noise=0.0):
    """A model whose adapter shifts logprobs by effect, and whose repeated run differs by noise."""
    calls = []

    def probe(ids, use_adapter):
        calls.append(use_adapter)
        shift = effect if use_adapter else noise * (calls.count(False) > 3)
        return [7, 8], [{7: -0.1 + shift, 9: -3.0 - shift}, {8: -0.2 + shift, 9: -2.0 - shift}], "text"
    return probe


def test_adapter_effect_threshold():
    prompts = [[1, 2], [3], [4]]
    assert not adapter_check.check_adapter(fake_probe(0.0), prompts)["active"]
    assert not adapter_check.check_adapter(fake_probe(0.05, noise=0.05), prompts)["active"]
    assert adapter_check.check_adapter(fake_probe(0.1), prompts)["active"]
    assert adapter_check.check_adapter(fake_probe(0.4, noise=0.05), prompts)["active"]
    # After the answers diverge the context differs, these positions are not compared.
    d = adapter_check.mean_difference([([1, 2, 3], [{1: 0.0}, {2: 0.0}, {3: 0.0}])], [([1, 5, 3], [{1: 0.0}, {2: -1.0}, {3: -9.0}])])
    assert d == {"mean": 0.5, "max": 1.0, "positions": 2}


def test_inactive_adapter_stops_generation(tmp_path, disk, store):
    cfg = RunConfig(work_dir=str(tmp_path), smoke_test=True)
    folder = cfg.run_dir / cfg.answers_name
    folder.mkdir(parents=True)
    with pytest.raises(RuntimeError, match=r"not active.*0\.0000, threshold 0\.0200"):
        generate.verify_adapter(cfg, fake_probe(0.0), [[1]], store)
    saved = json.loads((folder / ADAPTER_CHECK).read_text(encoding="utf-8"))
    assert saved["active"] is False and f"{PREFIX}{cfg.answers_name}/{ADAPTER_CHECK}" in disk.files
    with pytest.raises(RuntimeError, match=r"0\.0100.*almost.*untrained.*require_adapter_effect=False"):
        generate.verify_adapter(cfg, fake_probe(0.01), [[1]], store)
    cfg.require_adapter_effect = False
    generate.verify_adapter(cfg, fake_probe(0.0), [[1]], store)  # only a warning


def test_vllm_calls(tmp_path, monkeypatch):
    """vLLM arguments: a probe with and without lora_request, one prompt per call, without reading the prefix cache."""
    calls = []

    class LLM:
        def __init__(self, **kw):
            pass

        def generate(self, prompts, params, lora_request=None, use_tqdm=True):
            calls.append((prompts, params, lora_request))
            out = SimpleNamespace(text="t", token_ids=[3], logprobs=[{3: SimpleNamespace(logprob=-0.5)}])
            return [SimpleNamespace(outputs=[out], prompt_token_ids=prompts[0]["prompt_token_ids"])]
    modules = {"vllm": SimpleNamespace(LLM=LLM, SamplingParams=lambda **k: k), "vllm.lora": SimpleNamespace(),
               "vllm.lora.request": SimpleNamespace(LoRARequest=lambda *a: a)}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(generate, "current_profile", lambda cfg: PROFILES[-1])
    _, probe = generate.make_vllm_generate(RunConfig(work_dir=str(tmp_path)), tmp_path)
    assert probe([1, 2], True) == probe([1, 2], False) == ([3], [{3: -0.5}], "t")
    assert [c[2] for c in calls] == [("adapter", 1, str(tmp_path)), None]
    assert all(c[1]["temperature"] == 0 and c[1]["skip_reading_prefix_cache"] for c in calls)


# ---------- Generation when Yandex Disk fails ----------
def answer_rows(calls):
    def run_chunk(chunk):
        calls.append(len(chunk))
        return [{"id": i, "sample": k, "seed": s, "text": "a b", "finish_reason": "stop"} for i, k, s, _ in chunk]
    return run_chunk


def test_disk_failure_during_generation_keeps_answers(tmp_path, disk, store):
    store.part_bytes, store.retries = 10 ** 6, 2
    cfg = RunConfig(work_dir=str(tmp_path), n_samples=2, gen_chunk_examples=2)
    prompts, calls = {str(i): [1] for i in range(6)}, []
    disk.fail_times("PUT", "part-", "507", 99)
    assert generate.run_split(cfg, "test", prompts, answer_rows(calls), store) == 12  # the failure did not stop generation
    folder = cfg.run_dir / cfg.answers_name / "test"
    assert sum(calls) == 12 and len(ans.read_answers(folder)) == 12
    disk.faults.clear()
    assert generate.run_split(cfg, "test", prompts, None, store) == 0  # the repeat only finishes the upload
    remote = {k.rsplit("/")[-1]: v for k, v in disk.files.items() if "part-" in k}
    assert remote == {p.name: p.read_bytes() for p in ans.part_paths(folder)} and len(remote) == 3


def test_damaged_remote_part_is_recomputed(tmp_path, disk, store):
    store.part_bytes = 10 ** 6
    cfg = RunConfig(work_dir=str(tmp_path / "a"), n_samples=2, gen_chunk_examples=2)
    prompts, calls = {str(i): [1] for i in range(4)}, []
    generate.run_split(cfg, "test", prompts, answer_rows(calls), store)
    key = f"{PREFIX}{cfg.answers_name}/test/part-0001.jsonl"
    disk.files[key] = disk.files[key][:-20]
    cfg.work_dir, calls = str(tmp_path / "b"), []
    assert generate.run_split(cfg, "test", prompts, answer_rows(calls), store) == 4
    assert len(disk.files[key].splitlines()) == 4


def test_generation_does_not_start_without_remote_list(tmp_path, disk, store):
    store.retries = 2
    disk.fail_times("GET /v1/disk/resources", "answers", "503", 99)
    with pytest.raises(RuntimeError, match="again.*use_yadisk=False"):
        generate.run_split(RunConfig(work_dir=str(tmp_path)), "test", {"1": [1]}, None, store)


# ---------- Yandex Disk no longer accepts files ----------
@pytest.fixture
def trained(two_trainings, disk, store, monkeypatch):
    """A run with a trained local adapter and a checkpoint on Yandex Disk, after which the upload limit is exhausted."""
    cfg, adapter = two_trainings.make("s", "A1")
    for name in ("results_genseed0", "logs"):
        (cfg.run_dir / name).mkdir(parents=True)
    (cfg.run_dir / "results_genseed0" / "metrics.json").write_text("{}")
    for name in ("environment.txt", "gpu.txt"):
        (cfg.run_dir / name).write_text("x")
    store.upload_bundle(fake_checkpoint(cfg.run_dir / "checkpoints", 8), "checkpoints/step-000008")
    asked = disk.exhaust_limit()
    return SimpleNamespace(cfg=cfg, adapter=adapter, asked=asked, train=lambda: two_trainings.train(cfg))


def test_limit_after_training_goes_on_to_generation(trained, disk, store, capsys):
    cfg, store.backoff = trained.cfg, 1000  # any retry with a pause would hang the test
    trained.train()  # no error here, the GPU does not idle
    out = capsys.readouterr().out
    assert "adapter was NOT uploaded" in out and "limit of Yandex Disk is exhausted" in out and "The last cell" in out
    assert remote_steps(disk) == {"step-000008"} and (cfg.run_dir / "checkpoints" / "step-000008").exists()
    calls = []
    generate.prepare_folder(cfg, trained.adapter, store)
    assert generate.run_split(cfg, "test", {str(i): [1] for i in range(4)}, answer_rows(calls), store) == 8 and sum(calls) == 8

    runner.save_results(cfg, store, lambda p: None)
    out = capsys.readouterr().out
    assert "adapter: MISSING" in out and "answers test: MISSING" in out and "results archive: MISSING" in out
    assert str(trained.adapter) in out and "File needed for the analysis" in out
    assert remote_steps(disk) == {"step-000008"}

    disk.faults.clear()  # the limit has recovered: the last cell uploads everything and removes the checkpoints
    archive = runner.save_results(cfg, store, lambda p: None)
    out = capsys.readouterr().out
    assert "adapter: present" in out and "answers test: present" in out and "results archive: present" in out and "MISSING" not in out
    assert store.bundle_manifest("adapter") and not remote_steps(disk) and PREFIX + archive.name in disk.files
    assert f"{PREFIX}{cfg.answers_name}/{ans.IDENTITY}" in disk.files


def test_other_errors_at_the_end_of_training_also_do_not_stop(trained, disk, store, capsys):
    disk.faults.clear()
    store.retries = 2
    disk.fail_times("PUT", "adapter/", "507", 99)
    trained.train()
    assert "adapter was NOT uploaded" in capsys.readouterr().out and store.bundle_manifest("adapter") is None


def test_disk_check_before_start(trained, disk, store, capsys):
    cfg, check = trained.cfg, lambda c: runner.check_disk(c, store)
    check(cfg)  # the adapter is ready locally: only generation remains, it does not need writing
    assert "The adapter is ready" in capsys.readouterr().out
    (trained.adapter / "train_meta.json").unlink()
    with pytest.raises(RuntimeError, match="limit of Yandex Disk is exhausted.*Training was not started.*train_without_upload=True"):
        check(cfg)
    cfg.train_without_upload = True
    check(cfg)
    assert "is lost after a session break" in capsys.readouterr().out
    smoke = RunConfig(work_dir=cfg.work_dir, smoke_test=True, train_without_upload=True)
    with pytest.raises(RuntimeError, match="Training was not started"):  # the smoke test checks Yandex Disk too
        check(smoke)
    disk.faults.clear()
    store.part_bytes = 10 ** 8
    check(cfg)
    assert "Trial file uploaded, downloaded and verified" in capsys.readouterr().out
    store.retries = 2
    disk.faults.append(lambda method, path, d: "503" if method == "GET /v1/disk/resources" else None)
    with pytest.raises(YaDiskError):  # unreadable: always a stop
        check(cfg)


@pytest.fixture
def needs(store, monkeypatch):
    """How much space each check of Yandex Disk required."""
    asked = []
    monkeypatch.setattr(store, "self_check", lambda need_bytes: asked.append(need_bytes) or {"free": 10 ** 11, "upload_mb_s": 50})
    return asked


def test_incomplete_bundles_are_not_counted_as_ready(tmp_path, disk, store, needs, capsys):
    cfg = RunConfig(work_dir=str(tmp_path / "new"))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"w" * 2500)
    full = cfg.disk_need_bytes()
    for path, rel, ready in ((fake_checkpoint(tmp_path / "up", 8), "checkpoints/step-000008", {"has_checkpoint": True}),
                             (adapter, "adapter", {"has_checkpoint": True, "has_adapter": True})):
        store.upload_bundle(path, rel)
        manifest = disk.files.pop(f"{PREFIX}{rel}/MANIFEST.json")  # the upload broke off: the parts are there, the manifest is not
        before = needs[-1] if needs else full
        runner.check_disk(cfg, store)
        assert needs[-1] == before and "has no complete bundle" in capsys.readouterr().out
        disk.files[f"{PREFIX}{rel}/MANIFEST.json"] = manifest
        runner.check_disk(cfg, store)
        assert needs[-1] == cfg.disk_need_bytes(**ready) < before and "complete bundle" not in capsys.readouterr().out
    store.upload_bundle(fake_checkpoint(tmp_path / "up", 9), "checkpoints/step-000009")
    del disk.files[f"{PREFIX}adapter/MANIFEST.json"], disk.files[f"{PREFIX}checkpoints/step-000009/MANIFEST.json"]
    runner.check_disk(cfg, store)  # the newest checkpoint is incomplete, but there is an earlier one
    assert needs[-1] == cfg.disk_need_bytes(has_checkpoint=True)


def test_answers_of_lost_adapter_stop_before_training(two_trainings, tmp_path, disk, store, needs):
    """The adapter did not fit on Yandex Disk, the answers did, the session ended."""
    cfg, adapter = two_trainings.make("s1", "A1")
    store.upload_bundle(fake_checkpoint(tmp_path / "up", 8), "checkpoints/step-000008")
    new = RunConfig(**{**cfg.to_dict(), "work_dir": str(tmp_path / "s2")})
    runner.check_disk(new, store)  # ordinary resumption of training: no answers yet
    store.retries = 2
    disk.fail_times("PUT", "adapter/", "507", 99)
    two_trainings.train(cfg)
    disk.faults.clear()
    generate.prepare_folder(cfg, adapter, store)
    generate.run_split(cfg, "test", {"1": [1]}, answer_rows([]), store)
    before = dict(disk.files)

    runner.check_disk(cfg, store)  # the same session: the adapter exists locally
    checked = len(needs)
    new.train_without_upload = True  # allows training without upload, but not mixing answers
    with pytest.raises(RuntimeError, match=f"(?s)Training was not started.*{cfg.answers_name}.*rename the folder {cfg.answers_name}") as e:
        runner.check_disk(new, store)
    assert "test: answer files 1" in str(e.value) and len(needs) == checked and disk.files == before
    identity = disk.files.pop(f"{PREFIX}{cfg.answers_name}/{ans.IDENTITY}")  # answers without an identity file are foreign too
    with pytest.raises(RuntimeError, match="Training was not started"):
        runner.check_disk(new, store)
    disk.files[f"{PREFIX}{cfg.answers_name}/{ans.IDENTITY}"] = identity
    smoke = RunConfig(work_dir=str(tmp_path / "s2"), smoke_test=True)
    assert smoke.answers_name == cfg.answers_name
    runner.check_disk(smoke, store)  # the smoke test deletes its files itself

    two_trainings.train(cfg)  # the adapter is uploaded: a new session continues as usual
    runner.check_disk(new, store)


# ---------- Last cell ----------
def test_last_cell_notices_other_adapter_on_disk(trained, two_trainings, disk, store, capsys):
    disk.faults.clear()
    other, _ = two_trainings.make("parallel", "A2")
    two_trainings.train(other)
    uploaded = {k: v for k, v in disk.files.items() if k.startswith(PREFIX + "adapter/")}
    cfg = trained.cfg
    generate.prepare_folder(cfg, trained.adapter, store)
    generate.run_split(cfg, "test", {"1": [1]}, answer_rows([]), store)
    capsys.readouterr()
    runner.save_results(cfg, store, lambda p: None)
    out = capsys.readouterr().out
    assert "adapter: ANOTHER ONE" in out and "adapter: present" not in out and "an adapter from another training run" in out
    assert str(trained.adapter) in out and "answers test: present" in out and "File needed for the analysis" in out
    assert uploaded and all(disk.files[k] == v for k, v in uploaded.items())

    for key in uploaded:  # the advice from the message: rename the folder and run the cell again
        disk.files[key.replace("/adapter/", "/adapter_other/")] = disk.files.pop(key)
    runner.save_results(cfg, store, lambda p: None)
    out = capsys.readouterr().out
    assert "adapter: present" in out and "WARNING" not in out


def test_results_are_downloaded_even_if_disk_is_down(trained, disk, store, capsys):
    cfg, store.retries, downloaded = trained.cfg, 2, []
    disk.faults.clear()
    files = dict(disk.files)
    disk.faults.append(lambda method, path, d: "503" if method.startswith(("GET", "PUT /")) else None)
    runner.save_results(cfg, store, lambda p: downloaded.append(p) or disk.files == files or pytest.fail("Yandex Disk before the browser"))
    assert len(downloaded) == 1 and os.path.getsize(downloaded[0]) > 0
    out = capsys.readouterr().out
    assert "were not uploaded to Yandex Disk" in out and "adapter: UNKNOWN" in out
    disk.faults.clear()
    archive = runner.save_results(cfg, store, downloaded.append)
    assert disk.files[PREFIX + archive.name] == archive.read_bytes()


# ---------- Processes of a stage ----------
def alive(pid):
    return pid in supervise.process_table()


CHILD = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"
SPAWN = ("import subprocess, sys, os, signal, time\n"
         f"p = subprocess.Popen([sys.executable, '-c', {CHILD!r}], start_new_session=%s)\n"
         "time.sleep(1)\nprint('child', p.pid, flush=True)\n")


@pytest.fixture
def stage(tmp_path, monkeypatch):
    """Starts a stage with the given code. Returns the id of the child process from its output."""
    def start(body, on_child=lambda pid: None, new_session=False):
        (tmp_path / "stage_mod.py").write_text(SPAWN % new_session + body)
        pids = []

        def fake_print(*a, **k):
            if a and str(a[0]).startswith("child"):
                pids.append(int(a[0].split()[1]))
                on_child(pids[0])
        monkeypatch.setattr(runner, "print", fake_print, raising=False)
        error = None
        try:
            runner.run_stage(sys.executable, tmp_path, "stage_mod", RunConfig(work_dir=str(tmp_path / "runs")))
        except BaseException as e:
            error = e
        return pids[0], error
    return start


@pytest.mark.usefixtures("linux")
@pytest.mark.parametrize("new_session", [False, True])
def test_stopped_cell_kills_whole_tree(stage, new_session):
    def stop(pid):
        assert alive(pid)
        raise KeyboardInterrupt
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])  # a process outside this stage
    try:
        pid, error = stage("time.sleep(60)\n", stop, new_session)
        assert isinstance(error, KeyboardInterrupt) and not alive(pid)
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


@pytest.mark.usefixtures("linux")
def test_dead_main_process_does_not_hang_reading(stage):
    """The main process is killed while its descendant keeps stdout open, like EngineCore."""
    t = time.time()
    pid, error = stage("os.kill(os.getpid(), signal.SIGKILL)\n")
    assert "code 137" in str(error) and "insufficient RAM" in str(error)
    assert time.time() - t < 30 and not alive(pid)


@pytest.mark.usefixtures("linux")
def test_normal_exit_leaves_no_children(stage):
    t = time.time()
    pid, error = stage("")
    assert error is None and not alive(pid) and time.time() - t < 30


@pytest.mark.usefixtures("linux")
def test_killed_kernel_takes_stage_down(tmp_path):
    """Kernel restart: the stage runs in its own session but must end together with the kernel."""
    (tmp_path / "stage_mod.py").write_text(SPAWN % False + "time.sleep(60)\n")
    code = ("import sys\nfrom llm_sft import runner\nfrom llm_sft.config import RunConfig\n"
            f"runner.run_stage(sys.executable, {str(tmp_path)!r}, 'stage_mod', RunConfig(work_dir={str(tmp_path / 'runs')!r}))\n")
    kernel = subprocess.Popen([sys.executable, "-u", "-c", code], stdout=subprocess.PIPE, text=True,
                              env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    pid = next(int(line.split()[1]) for line in kernel.stdout if line.startswith("child"))
    os.kill(kernel.pid, signal.SIGKILL)
    kernel.wait()
    wait_for(lambda: not alive(pid), 25)


@pytest.mark.usefixtures("linux")
def test_error_text_contains_reason(tmp_path):
    (tmp_path / "bad_mod.py").write_text("raise RuntimeError('Run the cell again')\n")
    with pytest.raises(RuntimeError, match="RuntimeError: Run the cell again"):
        runner.run_stage(sys.executable, tmp_path, "bad_mod", RunConfig(work_dir=str(tmp_path / "runs")))


@pytest.mark.usefixtures("linux")
def test_out_of_memory_is_found_far_from_the_end(tmp_path):
    (tmp_path / "bad_mod.py").write_text("print('torch.OutOfMemoryError: CUDA out of memory')\n"
                                         "print('traceback\\n' * 100)\nraise RuntimeError('Engine core failed')\n")
    with pytest.raises(RuntimeError, match="Out of GPU memory"):
        runner.run_stage(sys.executable, tmp_path, "bad_mod", RunConfig(work_dir=str(tmp_path / "runs")))


def test_busy_gpu_warning(tmp_path, monkeypatch, capsys):
    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/sh\ncase "$1" in *memory.used) echo $USED;; *) echo "4242, python3, 18000";; esac\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("USED", "3")
    assert runner.warn_if_gpu_busy(wait=0) == 3 and capsys.readouterr().out == ""
    monkeypatch.setenv("USED", "18432")
    runner.warn_if_gpu_busy(wait=0)
    out = capsys.readouterr().out
    assert "18.0 GiB" in out and "4242" in out


# ---------- Miscellaneous ----------
def test_half_created_venv_is_recreated(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(runner, "sh", lambda cmd, **k: commands.append([str(c) for c in cmd]) or "")
    monkeypatch.setattr(runner.shutil, "which", lambda n: "uv")
    (tmp_path / "half" / "lib").mkdir(parents=True)
    runner.install_env(tmp_path / "half", "r.txt")
    runner.install_env(tmp_path / "new", "r.txt")
    assert "--clear" in commands[0] and "--clear" not in commands[2]


def test_backend_is_part_of_identity():
    with pytest.raises(RuntimeError, match="backend"):
        ckpt.check_identity(RunConfig(backend="unsloth").train_identity(), RunConfig(backend="hf").train_identity(), "Checkpoint")


def test_delete_stays_inside_run_and_reports_timeout(disk, store, tmp_path, monkeypatch):
    for rel in ("../other", "a/../../other", "", "/"):
        with pytest.raises(YaDiskError):
            store.delete(rel)
    store.upload_bundle(fake_checkpoint(tmp_path, 1), "b")
    monkeypatch.setattr(store, "stat", lambda rel: {"type": "dir"})  # Yandex Disk replied 202, but the folder does not disappear
    store.verify_seconds = 0.05
    with pytest.raises(YaDiskError, match="did not disappear"):
        store.delete("b")


def test_403_names_both_reasons(disk, store):
    disk.fail_times("GET /v1/disk", "", "403", 1)
    with pytest.raises(YaDiskError, match="rights or Yandex Disk is full") as e:
        store.info()
    assert TOKEN not in str(e.value)
