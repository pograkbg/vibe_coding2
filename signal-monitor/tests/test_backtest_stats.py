import numpy as np
import pandas as pd
import pytest

from src.backtest_stats import stats_table


def _df(closes):
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0})


def _row(table, sid, h):
    return table[(table["signal_id"] == sid) & (table["horizon_days"] == h)].iloc[0]


def test_forward_returns_match_hand_calculation():
    closes = [100, 110, 90, 120, 100, 130, 80, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
    df = _df(closes)
    trig = pd.Series(False, index=df.index)
    trig.iloc[0] = True  # 기준 100 -> 5거래일 뒤 close[5]=130 => +30%
    trig.iloc[1] = True  # 기준 110 -> 5거래일 뒤 close[6]=80  => -27.27%
    results = {"S": pd.DataFrame({"triggered": trig, "value": 0.0, "note": ""})}

    t = stats_table(df, results, min_sample=1)
    r5 = _row(t, "S", 5)
    expected_mean = ((130 / 100 - 1) + (80 / 110 - 1)) / 2 * 100
    assert r5["n"] == 2
    assert r5["mean_pct"] == pytest.approx(expected_mean)
    assert r5["win_rate_pct"] == pytest.approx(50.0)


def test_last_bars_without_enough_future_are_excluded():
    df = _df([100.0] * 10)
    trig = pd.Series(False, index=df.index)
    trig.iloc[-1] = True  # 미래 데이터 없음 -> 제외
    trig.iloc[-6] = True  # 5거래일 뒤 존재 -> 포함
    results = {"S": pd.DataFrame({"triggered": trig, "value": 0.0, "note": ""})}
    t = stats_table(df, results, min_sample=1)
    assert _row(t, "S", 5)["n"] == 1
    assert _row(t, "S", 20)["n"] == 0
    assert np.isnan(_row(t, "S", 20)["mean_pct"])


def test_small_sample_flag():
    df = _df([100.0] * 30)
    trig = pd.Series(False, index=df.index)
    trig.iloc[0] = True
    results = {"S": pd.DataFrame({"triggered": trig, "value": 0.0, "note": ""})}
    t = stats_table(df, results)  # 기본 min_sample=30
    assert bool(_row(t, "S", 5)["small_sample"]) is True
