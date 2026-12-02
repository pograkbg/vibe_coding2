"""매도 시그널 단위 테스트 (PRD v2 §6.2) — 네트워크 불필요."""

import pandas as pd
import pytest

from src.signals.base import REGISTRY
from src.signals.sell import SellMaBreakdown, SellStopLoss, SellTargetReached, SellTrailingStop
from tests.helpers import make_ohlcv

SELL_IDS = ["SELL_STOP_LOSS", "SELL_TRAILING_STOP", "SELL_MA_BREAKDOWN", "SELL_MACD_BEAR_CROSS", "SELL_TARGET_REACHED"]


def _frame(closes, start="2024-01-01"):
    idx = pd.bdate_range(start, periods=len(closes), name="date")
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1000.0})


def test_all_sell_signals_are_registered_as_sell_with_valid_family():
    for sid in SELL_IDS:
        cls = REGISTRY[sid]
        assert cls.direction == "sell", sid
        assert cls.family in ("risk", "trend", "momentum", "valuation"), sid


def test_stop_loss_triggers_when_close_below_entry_minus_stop():
    df = _frame([100.0] * 10)
    trig = SellStopLoss({"stop_pct": 0.08}).compute(df, {"entry_price": 110.0})["triggered"]
    assert trig.all()  # 100 <= 110 * 0.92 = 101.2
    trig_ok = SellStopLoss({"stop_pct": 0.08}).compute(df, {"entry_price": 100.0})["triggered"]
    assert not trig_ok.any()  # 100 > 92


def test_stop_loss_disabled_without_entry_price():
    df = _frame([50.0] * 10)
    out = SellStopLoss().compute(df, {})
    assert not out["triggered"].any()
    assert out["note"].iloc[-1] == "진입가 미입력"


def test_stop_loss_ignores_bars_before_entry_date():
    df = _frame([80.0] * 20)
    entry_date = df.index[10]
    trig = SellStopLoss().compute(df, {"entry_price": 100.0, "entry_date": entry_date})["triggered"]
    assert not trig.iloc[:10].any()
    assert trig.iloc[10:].all()


def test_trailing_stop_fires_after_drop_from_peak_but_not_while_rising():
    closes = [100 + i for i in range(30)] + [100.0] * 10  # 129까지 상승 후 급락
    df = _frame(closes)
    trig = SellTrailingStop({"window": 20, "atr_period": 14, "atr_mult": 2.0}).compute(df)["triggered"]
    assert not trig.iloc[:25].any()
    assert trig.iloc[-1]


def test_ma_breakdown_requires_two_consecutive_closes_below():
    closes = [100.0] * 25 + [90.0, 90.0, 90.0]
    df = _frame(closes)
    trig = SellMaBreakdown({"window": 20}).compute(df)["triggered"]
    assert not trig.iloc[25]  # 첫 이탈 봉은 아직 확정 아님
    assert trig.iloc[26]  # 2봉 연속 이탈


def test_target_reached_uses_take_profit_price():
    df = _frame([100.0, 105.0, 110.0, 115.0])
    trig = SellTargetReached().compute(df, {"take_profit_price": 110.0})["triggered"]
    assert list(trig) == [False, False, True, True]
    none = SellTargetReached().compute(df, {})
    assert not none["triggered"].any()


@pytest.mark.parametrize("sid", SELL_IDS)
def test_sell_signal_at_t_uses_only_past_data_with_entry_context(sid):
    """보유 정보가 있을 때도 룩어헤드가 없어야 합니다 (PRD v2 §9.1)."""
    full = make_ohlcv(300, seed=5)
    cut = 200
    prefix = full.iloc[:cut]
    ctx = {
        "target_price": None,
        "entry_price": float(full["close"].iloc[50]),
        "entry_date": full.index[50],
        "take_profit_price": float(full["close"].iloc[50]) * 1.1,
    }
    cls = REGISTRY[sid]
    a = cls().compute(full, ctx).iloc[:cut]["triggered"]
    b = cls().compute(prefix, ctx)["triggered"]
    pd.testing.assert_series_equal(a, b, check_names=False)
