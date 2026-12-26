import pickle
import traceback

import pytest

pytest.importorskip("requests")
from conftest import make_store
from fake_yadisk import LIMIT_423, TOKEN, FakeDisk
from yadisk_store import MANIFEST, UploadLimitReached, YaDiskError, YaDiskStore


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "ck"
    (d / "sub").mkdir(parents=True)
    (d / "weights.safetensors").write_bytes(bytes(range(256)) * 10)  # 3 parts of 1000
    (d / "sub" / "state.json").write_text("{}")
    (d / "empty").write_bytes(b"")
    return d


def same(a, b):
    files = lambda d: {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*") if p.is_file()}
    return files(a) == files(b)


def test_roundtrip_and_self_check(disk, store, folder, tmp_path):
    store.upload_bundle(folder, "checkpoints/step-000001", {"step": 1})
    assert "DimABSA/exp/run/checkpoints/step-000001/weights_safetensors-p002" in disk.files
    store.download_bundle("checkpoints/step-000001", tmp_path / "back")
    assert same(folder, tmp_path / "back")
    assert set(disk.auth_on_href) == {None}  # the token is not sent to the upload server
    assert store.self_check(need_bytes=100, probe_bytes=2500)["upload_mb_s"] > 0
    assert not [f for f in disk.files if "_probe_" in f]
    with pytest.raises(YaDiskError, match="free"):
        store.self_check(need_bytes=10 ** 12)


def test_network_drop_and_5xx_are_retried(disk, store, folder, tmp_path):
    disk.fail_times("PUT", "weights_safetensors-p001", "drop", 2)
    disk.fail_times("GET /v1/disk/resources/upload", "state_json", "503", 2)
    disk.fail_times("DOWN", "weights_safetensors-p002", "drop", 1)
    store.upload_bundle(folder, "b")
    store.download_bundle("b", tmp_path / "back")
    assert same(folder, tmp_path / "back")


def test_upload_limit_is_not_retried_but_busy_is(disk, store, folder, tmp_path, monkeypatch):
    disk.fail_times("GET /v1/disk/resources/upload", "state_json", "busy", 3)  # an ordinary 423: the resource is busy
    store.upload_bundle(folder, "b")
    asked = disk.exhaust_limit()
    for store.backoff in (0.01, 1000):  # with a pause of 1000 s a retry would be noticeable
        with pytest.raises(UploadLimitReached, match="limit of Yandex Disk is exhausted.*retries are useless.*Options") as e:
            store.upload_bundle(folder, "c")
        assert e.value.status == 423 and not e.value.retryable
    assert sum(asked.values()) == 2
    store.download_bundle("b", tmp_path / "back")  # reading and deleting still work
    store.delete("b")
    # If the error code differs, the limit is recognised by the text.
    monkeypatch.setitem(LIMIT_423, "error", "")
    with pytest.raises(UploadLimitReached):
        store.upload_bundle(folder, "d")


def test_corrupted_upload_is_resent(disk, store, folder):
    disk.fail_times("PUT", "weights_safetensors-p000", "corrupt", 1)
    store.upload_bundle(folder, "b")
    assert disk.put_count["DimABSA/exp/run/b/weights_safetensors-p000"] == 2
    assert store.bundle_manifest("b") is not None


def test_permanent_corruption_fails_and_bundle_stays_incomplete(disk, store, folder, tmp_path):
    disk.fail_times("PUT", "weights_safetensors-p002", "corrupt", 99)
    with pytest.raises(YaDiskError, match="mismatch"):
        store.upload_bundle(folder, "b")
    assert store.bundle_manifest("b") is None
    with pytest.raises(YaDiskError, match="incomplete"):
        store.download_bundle("b", tmp_path / "back")


def test_incomplete_if_part_lost_or_changed(disk, store, folder):
    store.upload_bundle(folder, "b")
    key = "DimABSA/exp/run/b/weights_safetensors-p001"
    data = disk.files.pop(key)
    assert store.bundle_manifest("b") is None
    disk.files[key] = b"Z" + data[1:]  # same size, different hash
    assert store.bundle_manifest("b") is None


def test_second_upload_resends_only_missing_parts(disk, store, folder):
    disk.fail_times("PUT", "weights_safetensors-p002", "507", 1)
    with pytest.raises(YaDiskError, match="no space left"):
        store.upload_bundle(folder, "b")
    store.upload_bundle(folder, "b")
    assert disk.put_count["DimABSA/exp/run/b/weights_safetensors-p000"] == 1
    assert store.bundle_manifest("b") is not None


def test_hash_appears_with_delay(disk, store, folder):
    disk.pending_hash["DimABSA/exp/run/b/weights_safetensors-p000"] = 3
    store.upload_bundle(folder, "b")
    assert store.bundle_manifest("b") is not None


def test_old_manifest_removed_before_overwrite(disk, store, folder):
    store.upload_bundle(folder, "b")
    (folder / "weights.safetensors").write_bytes(b"new" * 900)
    disk.fail_times("PUT", "weights_safetensors", "507", 1)
    with pytest.raises(YaDiskError):
        store.upload_bundle(folder, "b")
    assert f"DimABSA/exp/run/b/{MANIFEST}" not in disk.files


def test_token_never_leaks(disk, folder, capsys):
    logged = []
    errors = []
    store = make_store(disk, retries=2, log=logged.append)
    disk.fail_times("GET /v1/disk/resources/upload", "", "500", 99)
    with pytest.raises(YaDiskError) as e:
        store.upload_bundle(folder, "b")
    errors.append(e)
    bad = YaDiskStore(TOKEN + "x", "r", api_url=disk.url, retries=2, backoff=0.01, log=logged.append)
    with pytest.raises(YaDiskError, match="401") as e:
        bad.info()
    errors.append(e)
    down = YaDiskStore(TOKEN, "r", api_url="http://127.0.0.1:9", retries=2, backoff=0.01, log=logged.append)
    with pytest.raises(YaDiskError, match="network failure") as e:
        down.info()
    errors.append(e)
    disk2 = FakeDisk()
    disk2.fail_times("PUT", "", "drop", 99)
    with pytest.raises(YaDiskError, match="network failure") as e:
        make_store(disk2, retries=2, log=logged.append).upload_bundle(folder, "b")
    errors.append(e)
    text = "\n".join("".join(traceback.format_exception(e.type, e.value, e.tb)) for e in errors)
    text += "\n".join(map(str, logged)) + repr(store) + str(vars(store).keys()) + capsys.readouterr().out
    assert TOKEN not in text and "HREFSECRET" not in text
    with pytest.raises(TypeError):
        pickle.dumps(store)


def test_manifest_cannot_escape_folder(disk, store, folder, tmp_path):
    store.upload_bundle(folder, "b")
    key = f"DimABSA/exp/run/b/{MANIFEST}"
    disk.files[key] = disk.files[key].replace(b'"sub/state.json"', b'"../evil.json"')
    with pytest.raises(YaDiskError, match="Invalid file name"):
        store.download_bundle("b", tmp_path / "x" / "back")


def test_listdir_paging(disk, store):
    store.makedirs("many")
    for i in range(1203):
        disk.files[f"DimABSA/exp/run/many/f{i:04d}"] = b"1"
    assert len(store.listdir("many")) == 1203
