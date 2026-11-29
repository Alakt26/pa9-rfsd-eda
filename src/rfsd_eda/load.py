import contextlib
import json
import time
from datetime import date
from pathlib import Path

import aiohttp
import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ревизии закреплены: RFSD обновляют раз в год и правят прошлые годы задним числом
RFSD_REVISION = "bde9b8b129a8be582b66de4e30ed79c9187a8515"
NAMES_REVISION = "c474c3e6af66e06f03eafa5e7cee55f751a825e6"
RFSD_URL = (
    f"https://huggingface.co/datasets/irlspbru/RFSD/resolve/{RFSD_REVISION}/"
    "RFSD/year=2024/part-0.parquet"
)
NAMES_URL = (
    f"https://raw.githubusercontent.com/irlcode/RFSD/{NAMES_REVISION}/aux_data/"
    "descriptive_names_dict.csv"
)

# 4 нефинансовые + 16 строк отчётности = ровно 20
COLUMNS = [
    "age", "simplified", "lat", "lon",
    "line_1100", "line_1150", "line_1200", "line_1210", "line_1230",
    "line_1250", "line_1300", "line_1400", "line_1500", "line_1520",
    "line_1600", "line_2110", "line_2120", "line_2200", "line_2400",
    "line_2410",
]


class CountingFile:
    # обёртка над файлом, чтобы видеть сколько байт реально скачали

    def __init__(self, f, size=None):
        self.f = f
        self.size = size
        self.bytes_read = 0

    def read(self, n=-1):
        data = self.f.read(n)
        self.bytes_read += len(data)
        return data

    def seek(self, pos, whence=0):
        return self.f.seek(pos, whence)

    def tell(self):
        return self.f.tell()

    def close(self):
        self.f.close()

    @property
    def closed(self):
        return self.f.closed

    def readable(self):
        return True

    def seekable(self):
        return True


def with_retry(fn, tries=3, pause=2.0, sleep=time.sleep):
    attempt = 1
    while True:
        try:
            return fn()
        except FileNotFoundError:
            raise
        except (OSError, aiohttp.ClientError):
            if attempt >= tries:
                raise
            # hugging face иногда отвечает 429 или рвёт соединение, ждём и пробуем ещё
            sleep(pause * 2 ** (attempt - 1))
            attempt += 1


def open_remote(url=RFSD_URL, protocol="https", retry=with_retry):
    # cache_type="none" — иначе fsspec читает с запасом и байт уходит в разы больше
    fs = fsspec.filesystem(protocol)
    f = retry(lambda: fs.open(url, "rb", block_size=64 * 1024, cache_type="none"))
    return CountingFile(f, size=retry(lambda: fs.size(url)))


def pick_row_groups(total, n, seed=42):
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(total, size=min(n, total), replace=False).tolist())


def read_random_row_groups(source, n_groups=30, columns=None, seed=42, retry=with_retry):
    pf = retry(lambda: pq.ParquetFile(source, pre_buffer=True))
    groups = pick_row_groups(pf.num_row_groups, n_groups, seed)
    table = retry(lambda: pf.read_row_groups(groups, columns=columns))
    info = {
        "total_rows": pf.metadata.num_rows,
        "total_row_groups": pf.num_row_groups,
        "row_groups_read": len(groups),
        "rows_read": table.num_rows,
        "row_groups": groups,
    }
    return table.to_pandas(), info


def make_sample(raw, n_rows=1000, seed=42, columns=COLUMNS):
    # без отчётности у компании все финансовые строки пустые — смысла их брать нет
    filed = raw[raw["filed"] == 1]
    return filed.sample(n=n_rows, random_state=seed)[columns].reset_index(drop=True)


def load_names(src=NAMES_URL):
    names = pd.read_csv(src)
    return dict(zip(names["original"], names["descriptive"], strict=True))


def rename_columns(df, names):
    return df.rename(columns={c: names[c] for c in df.columns if c in names})


def download_sample(path, meta_path, url=RFSD_URL, n_groups=30, n_rows=1000, seed=42,
                    names_src=NAMES_URL):
    with contextlib.closing(open_remote(url)) as f:
        raw, info = read_random_row_groups(f, n_groups, ["filed", *COLUMNS], seed)
        info["file_size"] = f.size
        info["bytes_downloaded"] = f.bytes_read
    info["filed_share"] = float((raw["filed"] == 1).mean())
    # всё, что нужно, чтобы повторить выборку один в один
    info.update(seed=seed, n_rows=n_rows, source_url=url, names_source=str(names_src),
                downloaded_at=date.today().isoformat())

    sample = rename_columns(make_sample(raw, n_rows, seed), load_names(names_src))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False)
    Path(meta_path).write_text(json.dumps(info, indent=2))
    return sample, info


def load_sample(path="data/rfsd_2024_sample.csv", meta_path="data/rfsd_2024_meta.json",
                refresh=False, **kwargs):
    # по умолчанию берём сохранённую выборку, чтобы ноутбук работал без сети
    if refresh or not Path(path).exists():
        return download_sample(path, meta_path, **kwargs)
    return pd.read_csv(path), json.loads(Path(meta_path).read_text())
