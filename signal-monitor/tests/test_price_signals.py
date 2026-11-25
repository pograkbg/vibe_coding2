import numpy as np
import pandas as pd
import pytest

from src.signals.base import REGISTRY
from src.signals.price import MacdBullCross, MaGoldenCross, MaPullbackSupport, RsiRebound, VolumeSpike, Breakout20d, rsi
from src.signals.valuation import TargetPriceHit
from tests.helpers import flat_frame, make_ohlcv

PRICE_IDS = ["RSI_REBOUND", "MACD_BULL_CROSS", "MA_GOLDEN_CROSS", "MA_PULLBACK_SUPPORT", "BREAKOUT_20D", "VOLUME_SPIKE"]


def test_registry_has_seven_mvp_signals():
    assert set(PRICE_IDS + ["TARGET_PRICE_HIT"]) <= set(REGISTRY)
    assert len(PRICE_IDS) + 1 == 7


def test_rsi_is_100_on_strictly_rising_and_0_on_strictly_falling():
    idx = pd.bdate_range("2024-01-01", periods=40)
    up = pd.Series(np.arange(40, dtype=float) + 100, index=idx)
    down = pd.Series(np.arange(40, 0, -1, dtype=float) + 100, index=idx)
    assert rsi(up, 14).iloc[-1] == pytest.approx(100.0)
    assert rsi(down, 14).iloc[-1] == pytest.approx(0.0)


def test_rsi_rebound_triggers_only_on_upward_cross_of_threshold():
    idx = pd.bdate_range("2024-01-01", periods=60)
    close = pd.Series(np.r_[np.linspace(150, 100, 40), np.linspace(100, 130, 20)], index=idx)
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0})
    out = RsiRebound().compute(df)
    trig = out["triggered"]
    assert trig.any()
    r = rsi(close, 14)
    assert (r.shift(1)[trig] < 30).all()
    assert (r[trig] >= 30).all()


def test_breakout_fires_only_when_close_exceeds_prior_20d_high():
    df = flat_frame(40, price=100.0)
    df.iloc[30:, df.columns.get_loc("close")] = 105.0
    df.iloc[30:, df.columns.get_loc("high")] = 105.5
    out = Breakout20d().compute(df)
    assert out["triggered"].iloc[30]
    assert not out["triggered"].iloc[:30].any()
    assert not out["triggered"].iloc[31:].any()


def test_volume_spike_requires_volume_and_price_up():
    df = flat_frame(40, price=100.0, volume=100.0)
    df.iloc[30, df.columns.get_loc("volume")] = 300.0
    df.iloc[30, df.columns.get_loc("close")] = 101.0  # 상승 마감
    out = VolumeSpike().compute(df)
    assert out["triggered"].iloc[30]
    assert out["value"].iloc[30] == pytest.approx(3.0)

    df2 = df.copy()
    df2.iloc[30, df2.columns.get_loc("close")] = 99.0  # 하락 마감이면 제외
    assert not VolumeSpike().compute(df2)["triggered"].iloc[30]


def test_target_price_hit_and_missing_target():
    df = flat_frame(40, price=95.0)
    out = TargetPriceHit().compute(df, {"target_price": 100.0})
    assert out["triggered"].all()
    assert out["value"].iloc[0] == pytest.approx(-5.0)

    none_out = TargetPriceHit().compute(df, {"target_price": None})
    assert not none_out["triggered"].any()
    assert none_out["note"].eq("").all()


def test_golden_cross_fires_on_long_downtrend_then_rally():
    idx = pd.bdate_range("2024-01-01", periods=200)
    close = pd.Series(np.r_[np.linspace(150, 80, 120), np.linspace(80, 160, 80)], index=idx)
    df = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1.0})
    assert MaGoldenCross().compute(df)["triggered"].any()


@pytest.mark.parametrize("sid", PRICE_IDS)
def test_triggered_is_bool_and_aligned(sid):
    df = make_ohlcv(300, seed=1)
    out = REGISTRY[sid]().compute(df)
    assert list(out.columns) == ["triggered", "value", "note"]
    assert out.index.equals(df.index)
    assert out["triggered"].dtype == bool
    assert out["value"].dtype == float


def test_macd_and_pullback_triggers_are_consistent_with_their_conditions():
    df = make_ohlcv(400, seed=3)
    close = df["close"]
    macd_out = MacdBullCross().compute(df)
    ema_f = close.ewm(span=12, adjust=False).mean()
    ema_s = close.ewm(span=26, adjust=False).mean()
    macd = ema_f - ema_s
    sig = macd.ewm(span=9, adjust=False).mean()
    t = macd_out["triggered"]
    assert ((macd.shift(1) <= sig.shift(1))[t] & (macd > sig)[t]).all()

    pb = MaPullbackSupport().compute(df)["triggered"]
    sma = close.rolling(20).mean()
    assert ((df["low"] / sma - 1).abs() <= 0.01)[pb].all()
    assert (close > sma)[pb].all()
