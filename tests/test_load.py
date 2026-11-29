import json

import aiohttp
import fsspec
import pandas as pd
import pytest

from rfsd_eda import load

LOCAL_FS = fsspec.filesystem("file")


def test_counting_file_counts_bytes(fake_parquet):
    f = load.CountingFile(open(fake_parquet, "rb"), size=123)
    assert f.read(10) and f.bytes_read == 10
    f.seek(0)
    assert f.tell() == 0
    f.read()
    assert f.bytes_read == 10 + fake_parquet.stat().st_size
    assert f.readable() and f.seekable() and f.size == 123
    f.close()
    assert f.closed


def test_pick_row_groups_is_stable():
    a = load.pick_row_groups(100, 5, seed=1)
    assert a == load.pick_row_groups(100, 5, seed=1)
    assert a == sorted(a) and len(set(a)) == 5
    assert load.pick_row_groups(3, 10) == [0, 1, 2]


def test_read_random_row_groups(fake_parquet):
    df, info = load.read_random_row_groups(str(fake_parquet), n_groups=2, columns=["filed", "age"])
    assert list(df.columns) == ["filed", "age"]
    groups = load.pick_row_groups(6, 2)
    assert info == {"total_rows": 60, "total_row_groups": 6, "row_groups_read": 2, "rows_read": 20,
                    "row_groups": groups}


def test_retry_waits_and_gives_up():
    calls, pauses = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise aiohttp.ClientError("429")
        return "ok"

    assert load.with_retry(flaky, tries=3, pause=1.0, sleep=pauses.append) == "ok"
    assert pauses == [1.0, 2.0]

    def always_bad():
        raise OSError("сеть упала")

    pauses.clear()
    with pytest.raises(OSError):
        load.with_retry(always_bad, tries=2, pause=0.5, sleep=pauses.append)
    assert pauses == [0.5]


def test_retry_does_not_repeat_404():
    def missing():
        raise FileNotFoundError("нет файла")

    pauses = []
    with pytest.raises(FileNotFoundError):
        load.with_retry(missing, sleep=pauses.append)
    assert pauses == []


def test_revisions_are_pinned():
    assert load.RFSD_REVISION in load.RFSD_URL and "/main/" not in load.RFSD_URL
    assert load.NAMES_REVISION in load.NAMES_URL and "/main/" not in load.NAMES_URL


def test_make_sample_keeps_only_filed():
    raw = pd.DataFrame({"filed": [1, 0, 1, 1], "a": [1, 2, 3, 4], "b": [0, 0, 0, 0]})
    s = load.make_sample(raw, n_rows=2, seed=0, columns=["a"])
    assert list(s.columns) == ["a"] and len(s) == 2
    assert 2 not in s["a"].values


def test_names_and_rename(names_csv):
    names = load.load_names(names_csv)
    assert names["line_2110"] == "PL_revenue"
    df = pd.DataFrame(columns=["line_1600", "age"])
    assert list(load.rename_columns(df, names).columns) == ["B_assets", "age"]


def test_open_remote_uses_fsspec(fake_parquet, monkeypatch):
    monkeypatch.setattr(load.fsspec, "filesystem", lambda proto: LOCAL_FS)
    f = load.open_remote(str(fake_parquet))
    assert f.size == fake_parquet.stat().st_size
    f.close()


def test_download_and_load_sample(fake_parquet, names_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(load.fsspec, "filesystem", lambda proto: LOCAL_FS)
    out, meta = tmp_path / "s.csv", tmp_path / "m.json"

    s, info = load.load_sample(out, meta, url=str(fake_parquet), n_groups=6, n_rows=15,
                               names_src=names_csv)
    assert s.shape == (15, 20)
    assert "B_assets" in s.columns and "line_1600" not in s.columns
    assert info["rows_read"] == 60 and info["bytes_downloaded"] > 0
    assert abs(info["filed_share"] - 40 / 60) < 1e-9
    assert info["seed"] == 42 and info["n_rows"] == 15 and info["row_groups"] == list(range(6))
    assert info["source_url"] == str(fake_parquet) and info["downloaded_at"]
    assert json.loads(meta.read_text()) == info

    # второй раз — уже из файла, без «сети»
    monkeypatch.setattr(load, "download_sample", lambda *a, **k: 1 / 0)
    s2, info2 = load.load_sample(out, meta)
    assert s2.shape == (15, 20) and info2 == info
