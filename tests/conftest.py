import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import pytest  # noqa: E402

from rfsd_eda.load import COLUMNS  # noqa: E402


@pytest.fixture
def fake_parquet(tmp_path):
    # 60 строк, 6 групп по 10 — как маленький кусок настоящего файла
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.normal(1000, 300, 60) for c in COLUMNS})
    df["filed"] = [1.0, 0.0, 1.0] * 20
    df["simplified"] = rng.integers(0, 2, 60).astype(float)
    path = tmp_path / "part-0.parquet"
    pq.write_table(pa.Table.from_pandas(df), path, row_group_size=10)
    return path


@pytest.fixture
def names_csv(tmp_path):
    path = tmp_path / "names.csv"
    pd.DataFrame({
        "original": ["line_1600", "line_2110", "line_9999"],
        "descriptive": ["B_assets", "PL_revenue", "nothing"],
    }).to_csv(path, index=False)
    return path


@pytest.fixture
def firms():
    # руками собранные «компании», чтобы проверять тождества и флаги
    return pd.DataFrame({
        "age": [0, 5, 10, 60],
        "simplified": [1, 0, 1, 0],
        "lat": [55.7, 59.9, np.nan, 43.1],
        "lon": [37.6, 30.3, np.nan, 131.9],
        "B_noncurrent_assets": [0, 50, np.nan, 900],
        "B_fixed_assets": [0, 40, 0, 10],
        "B_current_assets": [100, 50, 10, 100],
        "B_inventories": [0, -5, 0, 20],
        "B_accounts_receivable": [50, 20, 5, 30],
        "B_cash_equivalents": [50, 10, 5, 50],
        "B_total_equity": [-20, 60, np.nan, 700],
        "B_longterm_liab": [0, 0, 0, 200],
        "B_shortterm_liab": [120, 40, 1, 100],
        "B_shortterm_payables": [100, 30, 1, 90],
        "B_assets": [100, 100, 10, 1000],
        "PL_revenue": [0, 300, np.nan, 50],
        "PL_cost_of_sales": [0, -200, 0, -40],
        "PL_profit_from_sales": [0, 100, 0, 10],
        "PL_net_profit": [-20, 80, 0, 200],
        "PL_income_tax": [0, -20, 0, -5],
    })
