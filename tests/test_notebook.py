"""Run the notebook's code on synthetic gold prices (the real gold.csv is not in the repo)."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")  # plt.show() does nothing

NOTEBOOK = Path(__file__).resolve().parents[1] / "ML_Gold_Price_Predictor.ipynb"


def notebook_code():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


@pytest.fixture(scope="module")
def ns(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", periods=1200)
    close = 1200 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(dates))))
    pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Close": close}).to_csv(folder / "gold.csv", index=False)

    old = Path.cwd()
    namespace = {"__name__": "__main__"}
    try:
        import os
        os.chdir(folder)
        exec(compile(notebook_code(), str(NOTEBOOK), "exec"), namespace)
    finally:
        os.chdir(old)
    return namespace


def test_notebook_runs_and_reports_metrics(ns):
    assert np.isfinite(ns["rmse"])
    assert np.isfinite(ns["total_return"]) and np.isfinite(ns["sharpe_ratio"])


def test_strategy_holds_gold_while_the_short_average_is_above_the_long_one(ns):
    df = ns["df"]
    held = df["SMA_50"] > df["SMA_200"]

    assert held.any()
    assert (df["Signal"] == held.astype(int)).all()
    # While invested, the strategy earns the market's return; otherwise nothing
    invested = df["Signal"].shift(1) == 1
    assert np.allclose(df.loc[invested, "Strategy_Return"], df.loc[invested, "Return"])
    assert (df.loc[df["Signal"].shift(1) == 0, "Strategy_Return"] == 0).all()


def test_total_return_matches_compounding_the_strategy_returns(ns):
    df = ns["df"]
    expected = (1 + df["Strategy_Return"].fillna(0)).prod() - 1

    assert ns["total_return"] == pytest.approx(expected)
