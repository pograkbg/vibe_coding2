"""매도(청산·경고) 시그널 (PRD v2 §6.2).

- 모든 시그널은 direction = "sell" 입니다. "청산 조건 충족" 알림이며 매도 권유가 아닙니다.
- 보유 정보는 ctx로 받습니다 (ctx가 없으면 해당 시그널은 발생하지 않습니다):
    entry_price        : 평균 매입가 (SELL_STOP_LOSS 필요)
    entry_date         : 진입일. 있으면 진입 이후 봉에만 손절·고점 계산을 적용
    take_profit_price  : 목표 청산가 (SELL_TARGET_REACHED 필요)
- 룩어헤드 방지: 모든 계산은 봉 t와 그 이전 데이터만 사용합니다 (rolling은 과거 방향).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.signals.base import Signal, register


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder 방식 ATR."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def _after_entry_mask(index: pd.Index, entry_date: Any) -> pd.Series | None:
    """entry_date가 있으면 진입일 이후(포함) 봉만 True. 없으면 None (전체 적용)."""
    if entry_date is None:
        return None
    ts = pd.Timestamp(entry_date)
    return pd.Series(index >= ts, index=index)


def _note(value: pd.Series, template: str) -> pd.Series:
    return pd.Series(
        [template.format(v) if pd.notna(v) else "" for v in value],
        index=value.index,
    )


def _empty(df: pd.DataFrame, note: str = "") -> pd.DataFrame:
    idx = df.index
    return pd.DataFrame(
        {
            "triggered": pd.Series(False, index=idx),
            "value": pd.Series(np.nan, index=idx, dtype=float),
            "note": pd.Series(note, index=idx),
        },
        index=idx,
    )


@register
class SellStopLoss(Signal):
    id = "SELL_STOP_LOSS"
    name = "손절선 이탈"
    family = "risk"
    direction = "sell"
    default_params: dict[str, Any] = {"stop_pct": 0.08}

    def compute(self, df, ctx=None):
        ctx = ctx or {}
        entry = ctx.get("entry_price")
        if entry is None or not float(entry) > 0:
            return _empty(df, "진입가 미입력")
        entry = float(entry)
        stop = float(self.params["stop_pct"])
        close = df["close"].astype(float)
        mask = _after_entry_mask(df.index, ctx.get("entry_date"))
        trig = close <= entry * (1 - stop)
        if mask is not None:
            trig = trig & mask
        value = (close / entry - 1) * 100
        return self._result(trig, value, _note(value, "진입가 대비 {:+.2f}%"))


@register
class SellTrailingStop(Signal):
    id = "SELL_TRAILING_STOP"
    name = "트레일링 스톱 이탈"
    family = "risk"
    direction = "sell"
    default_params: dict[str, Any] = {"window": 20, "atr_period": 14, "atr_mult": 2.0}

    def compute(self, df, ctx=None):
        ctx = ctx or {}
        window = int(self.params["window"])
        mask = _after_entry_mask(df.index, ctx.get("entry_date"))
        high = df["high"].astype(float)
        if mask is not None:
            high = high.where(mask)  # 진입 전 고점은 제외
        peak = high.rolling(window, min_periods=1).max()
        close = df["close"].astype(float)
        a = atr(df, int(self.params["atr_period"]))
        stop_level = peak * (1 - float(self.params["atr_mult"]) * a / close)
        trig = (close <= stop_level) & peak.notna()
        value = (close / peak - 1) * 100
        return self._result(trig, value, _note(value, "고점 대비 {:+.2f}%"))


@register
class SellMaBreakdown(Signal):
    id = "SELL_MA_BREAKDOWN"
    name = "추세선 이탈"
    family = "trend"
    direction = "sell"
    default_params: dict[str, Any] = {"window": 20}

    def compute(self, df, ctx=None):
        close = df["close"].astype(float)
        sma = close.rolling(int(self.params["window"])).mean()
        below = close < sma
        trig = below & below.shift(1, fill_value=False).astype(bool)  # 2봉 연속 마감 이탈
        value = (close / sma - 1) * 100
        return self._result(trig, value, _note(value, "추세선 대비 {:+.2f}%"))


@register
class SellMacdBearCross(Signal):
    id = "SELL_MACD_BEAR_CROSS"
    name = "MACD 하향 돌파"
    family = "momentum"
    direction = "sell"
    default_params: dict[str, Any] = {"fast": 12, "slow": 26, "signal": 9}

    def compute(self, df, ctx=None):
        close = df["close"].astype(float)
        macd = close.ewm(span=int(self.params["fast"]), adjust=False).mean() - close.ewm(
            span=int(self.params["slow"]), adjust=False
        ).mean()
        sig = macd.ewm(span=int(self.params["signal"]), adjust=False).mean()
        trig = (macd.shift(1) >= sig.shift(1)) & (macd < sig)
        value = macd - sig
        return self._result(trig, value, _note(value, "MACD-Sig {:+.2f}"))


@register
class SellTargetReached(Signal):
    id = "SELL_TARGET_REACHED"
    name = "목표 청산가 도달"
    family = "valuation"
    direction = "sell"
    default_params: dict[str, Any] = {}

    def compute(self, df, ctx=None):
        ctx = ctx or {}
        tp = ctx.get("take_profit_price")
        if tp is None or not float(tp) > 0:
            return _empty(df, "목표 청산가 미입력")
        tp = float(tp)
        close = df["close"].astype(float)
        trig = close >= tp
        value = (close / tp - 1) * 100
        return self._result(trig, value, _note(value, "목표가 대비 {:+.2f}%"))
