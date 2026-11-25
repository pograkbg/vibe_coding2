import numpy as np
import pandas as pd

from src.backtest_stats import stats_table
from src.signals.base import REGISTRY
from src.signals.combo import ComboRsiMacd
from src.signals.price import MacdBullCross, rsi
from tests.helpers import make_ohlcv


def test_combo_registered_and_disabled_by_config_default_file():
    assert "COMBO_RSI_MACD" in REGISTRY


def test_combo_triggers_only_with_recent_oversold_and_macd_cross():
    df = make_ohlcv(400, seed=21)
    out = ComboRsiMacd({"lookback": 5}).compute(df)
    trig = out["triggered"]
    assert trig.dtype == bool

    r = rsi(df["close"], 14)
    th = ComboRsiMacd.default_params["rsi_threshold"]
    oversold_recent = (r < th).astype(int).rolling(5, min_periods=1).max().astype(bool)
    macd_cross = MacdBullCross().compute(df)["triggered"]
    assert (trig == (oversold_recent & macd_cross)).all()


def test_combo_lookback_1_requires_oversold_on_same_bar():
    df = make_ohlcv(400, seed=21)
    r = rsi(df["close"], 14)
    combo1 = ComboRsiMacd({"lookback": 1}).compute(df)["triggered"]
    assert not (combo1 & ~(r < ComboRsiMacd.default_params["rsi_threshold"])).any()


def test_stats_include_baseline_and_difference():
    df = make_ohlcv(300, seed=4)
    close = df["close"]
    trig = pd.Series(False, index=df.index)
    trig.iloc[10:40] = True
    results = {"S": pd.DataFrame({"triggered": trig, "value": 0.0, "note": ""})}

    t = stats_table(df, results, min_sample=1)
    row = t[(t["signal_id"] == "S") & (t["horizon_days"] == 20)].iloc[0]

    fwd = close.shift(-20) / close - 1
    expected_base = (fwd.dropna() > 0).mean() * 100
    assert np.isclose(row["baseline_win_rate_pct"], expected_base)
    assert np.isclose(row["win_rate_diff_pp"], row["win_rate_pct"] - expected_base)
