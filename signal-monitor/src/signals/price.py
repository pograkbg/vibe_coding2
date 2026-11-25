"""1차 가격·거래량 시그널 6종 (모든 계산은 과거 데이터만 사용)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.signals.base import Signal, register


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder 방식 RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    # avg_loss == 0 이면 rs = inf -> RSI 100 (0/0 은 NaN 유지)
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def crosses_above(a: pd.Series, b: pd.Series) -> pd.Series:
    """전봉에는 a<=b, 당봉에는 a>b인 상향 돌파."""
    return (a.shift(1) <= b.shift(1)) & (a > b)


def _note(value: pd.Series, template: str) -> pd.Series:
    return pd.Series(
        [template.format(v) if pd.notna(v) else "" for v in value],
        index=value.index,
    )


@register
class RsiRebound(Signal):
    id = "RSI_REBOUND"
    name = "RSI 과매도 반등"
    family = "momentum"
    default_params: dict[str, Any] = {"period": 14, "threshold": 30}

    def compute(self, df, ctx=None):
        r = rsi(df["close"], int(self.params["period"]))
        th = float(self.params["threshold"])
        trig = (r.shift(1) < th) & (r >= th)
        return self._result(trig, r, _note(r, "RSI {:.1f}"))


@register
class MacdBullCross(Signal):
    id = "MACD_BULL_CROSS"
    name = "MACD 상향 돌파"
    family = "momentum"
    default_params: dict[str, Any] = {"fast": 12, "slow": 26, "signal": 9}

    def compute(self, df, ctx=None):
        close = df["close"]
        macd = (
            close.ewm(span=int(self.params["fast"]), adjust=False).mean()
            - close.ewm(span=int(self.params["slow"]), adjust=False).mean()
        )
        sig = macd.ewm(span=int(self.params["signal"]), adjust=False).mean()
        trig = crosses_above(macd, sig)
        value = macd - sig
        return self._result(trig, value, _note(value, "MACD-Sig {:+.2f}"))


@register
class MaGoldenCross(Signal):
    id = "MA_GOLDEN_CROSS"
    name = "이평선 골든크로스"
    family = "trend"
    default_params: dict[str, Any] = {"short": 20, "long": 60}

    def compute(self, df, ctx=None):
        close = df["close"]
        s = close.rolling(int(self.params["short"])).mean()
        l = close.rolling(int(self.params["long"])).mean()
        trig = crosses_above(s, l)
        value = (s / l - 1) * 100
        return self._result(trig, value, _note(value, "단기-장기 이격 {:+.2f}%"))


@register
class MaPullbackSupport(Signal):
    id = "MA_PULLBACK_SUPPORT"
    name = "이평선 지지 반등"
    family = "trend"
    default_params: dict[str, Any] = {"window": 20, "band": 0.01}

    def compute(self, df, ctx=None):
        close = df["close"]
        sma = close.rolling(int(self.params["window"])).mean()
        band = float(self.params["band"])
        touched = (df["low"] / sma - 1).abs() <= band
        trig = touched & (close > sma)
        value = (close / sma - 1) * 100
        return self._result(trig, value, _note(value, "SMA 이격 {:+.2f}%"))


@register
class Breakout20d(Signal):
    id = "BREAKOUT_20D"
    name = "20일 고가 돌파"
    family = "trend"
    default_params: dict[str, Any] = {"window": 20}

    def compute(self, df, ctx=None):
        prior_high = df["high"].shift(1).rolling(int(self.params["window"])).max()
        trig = df["close"] > prior_high
        value = (df["close"] / prior_high - 1) * 100
        return self._result(trig, value, _note(value, "돌파 {:+.2f}%"))


@register
class VolumeSpike(Signal):
    id = "VOLUME_SPIKE"
    name = "거래량 급증"
    family = "volume"
    default_params: dict[str, Any] = {"window": 20, "multiple": 2.0}

    def compute(self, df, ctx=None):
        vol = df["volume"]
        # 당일을 제외한 직전 N일 평균과 비교 (당일 거래량이 기준선을 끌어올리지 않도록)
        vma = vol.shift(1).rolling(int(self.params["window"])).mean()
        trig = (vol >= vma * float(self.params["multiple"])) & (df["close"] > df["close"].shift(1))
        value = vol / vma.replace(0, np.nan)
        return self._result(trig, value, _note(value, "거래량 {:.1f}배"))
