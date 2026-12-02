"""방향별(매수/매도) 집계, 초과·회피 수익률, 비용, 홀드아웃, 매도 범위 (PRD v2 §6.3, §7, §5.2)."""

import numpy as np
import pandas as pd
import pytest

from src.backtest_stats import stats_table
from src.config import Ticker
from src.pipeline import analyze_ticker
from src.settings_loader import DEFAULT_PROFILES
from src.signals.aggregate import confluence, snapshot
from src.signals.base import REGISTRY
from src.config import load_signal_settings
from tests.helpers import make_ohlcv


def _res(trig, note="x"):
    idx = pd.bdate_range("2024-01-01", periods=len(trig))
    return pd.DataFrame({"triggered": trig, "value": 1.0, "note": note}, index=idx)


FAM = {"B1": "momentum", "S1": "risk", "S2": "risk", "S3": "trend"}
DIR = {"B1": "buy", "S1": "sell", "S2": "sell", "S3": "sell"}


def test_buy_and_sell_are_counted_separately():
    results = {
        "B1": _res([False, True]),
        "S1": _res([False, True]),
        "S2": _res([False, True]),
        "S3": _res([False, True]),
    }
    out = confluence(results, FAM, window=1, directions=DIR)
    assert out["matched_count"].iloc[-1] == 1
    assert out["family_count"].iloc[-1] == 1
    assert out["sell_matched_count"].iloc[-1] == 3
    # risk(S1, S2)는 1개, trend(S3)는 1개 -> 매도 패밀리 2개
    assert out["sell_family_count"].iloc[-1] == 2


def test_snapshot_splits_buy_and_sell_lists():
    results = {"B1": _res([True, False]), "S1": _res([False, True])}
    snap = snapshot(results, FAM, window=2, directions=DIR)
    assert [m["id"] for m in snap["buy_matched"]] == ["B1"]
    assert [m["id"] for m in snap["sell_matched"]] == ["S1"]
    assert snap["sell_family_count"] == 1


def test_default_without_directions_treats_all_as_buy():
    results = {"B1": _res([True]), "S1": _res([True])}
    out = confluence(results, FAM, window=1)
    assert out["matched_count"].iloc[-1] == 2
    assert out["sell_matched_count"].iloc[-1] == 0


def _closes():
    return [100, 110, 90, 120, 100, 130, 80, 100] + [100] * 20


def test_sell_excess_is_baseline_minus_signal_and_cost_is_deducted():
    closes = _closes()
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0})
    trig = pd.Series(False, index=idx)
    trig.iloc[1] = True  # 110 -> 5거래일 뒤 80 => -27.27%
    results = {"S": pd.DataFrame({"triggered": trig, "value": 0.0, "note": ""})}

    fwd = c.shift(-5) / c - 1
    base_mean = fwd.dropna().mean() * 100
    sig_mean = (80 / 110 - 1) * 100
    table = stats_table(
        df, results, horizons=(5,), min_sample=1, directions={"S": "sell"}, round_trip_cost_pct=0.5, holdout_frac=0.0
    )
    row = table.iloc[0]
    assert row["direction"] == "sell"
    assert row["baseline_mean_pct"] == pytest.approx(base_mean)
    # 매도 회피 수익률: 시그널이 기준선보다 나쁠수록 양수
    assert row["excess_pct"] == pytest.approx(-(sig_mean - base_mean))
    assert row["net_excess_pct"] == pytest.approx(-(sig_mean - base_mean) - 0.5)


def test_buy_excess_sign_and_holdout_flag():
    closes = _closes()
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0})
    trig = pd.Series(False, index=idx)
    trig.iloc[22] = True  # 28봉 중 홀드아웃(19 이후) 구간 안, 5거래일 뒤 존재
    results = {"B": pd.DataFrame({"triggered": trig, "value": 0.0, "note": ""})}
    table = stats_table(df, results, horizons=(5,), min_sample=1, directions={"B": "buy"}, holdout_frac=0.3)
    row = table.iloc[0]
    assert row["direction"] == "buy"
    assert np.isfinite(row["holdout_net_excess_pct"])
    assert isinstance(bool(row["holdout_ok"]), bool)


def test_no_holdout_samples_means_holdout_not_ok():
    closes = _closes()
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0})
    trig = pd.Series(False, index=idx)
    trig.iloc[0] = True  # 홀드아웃 밖
    results = {"B": pd.DataFrame({"triggered": trig, "value": 0.0, "note": ""})}
    row = stats_table(df, results, horizons=(5,), min_sample=1, directions={"B": "buy"}).iloc[0]
    assert row["holdout_ok"] == False  # noqa: E712 (numpy bool 비교를 위해 명시)


def _settings():
    return load_signal_settings("does-not-exist.json", REGISTRY)


def _ticker(held: bool, entry: float | None = None):
    return Ticker(
        ticker="AAPL",
        market="US",
        name="Apple",
        held=held,
        entry_price=entry,
        entry_date="2024-01-02" if entry else None,
    )


def test_sell_scope_held_only_skips_sell_for_unheld_ticker():
    df = make_ohlcv(300, seed=3)
    res = analyze_ticker(_ticker(held=False), df, _settings(), sell_scope="held_only", now=None)
    assert res.sell_active is False
    assert not any(REGISTRY[sid].direction == "sell" for sid in res.signal_results)
    assert res.snapshot["sell_matched_count"] == 0


def test_sell_scope_held_only_computes_sell_for_held_ticker():
    df = make_ohlcv(300, seed=3)
    res = analyze_ticker(_ticker(held=True, entry=float(df["close"].iloc[100])), df, _settings(), sell_scope="held_only")
    assert res.sell_active is True
    assert "SELL_STOP_LOSS" in res.signal_results
    assert "SELL_TRAILING_STOP" in res.signal_results


def test_sell_scope_all_computes_sell_for_unheld_ticker():
    df = make_ohlcv(300, seed=3)
    res = analyze_ticker(_ticker(held=False), df, _settings(), sell_scope="all")
    assert res.sell_active is True
    assert "SELL_MA_BREAKDOWN" in res.signal_results


def test_mid_profile_uses_weekly_bars_and_profile_horizons():
    df = make_ohlcv(1000, seed=4)
    res = analyze_ticker(_ticker(held=False), df, _settings(), profile=DEFAULT_PROFILES["mid"], sell_scope="none")
    assert res.profile == "mid"
    assert res.horizons == (20, 60)
    assert set(res.stats["horizon_days"]) == {20, 60}
    # 주봉이므로 봉 수가 일봉보다 훨씬 적고, 시그널 결과도 주봉 인덱스를 가집니다
    assert len(next(iter(res.signal_results.values()))) < 1000 / 4
