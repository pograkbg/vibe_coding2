"""추세·모멘텀 시그널 (52주 고가 근접). 모든 계산은 봉 t와 그 이전 데이터만 사용합니다."""

from __future__ import annotations

from typing import Any

from src.signals.base import Signal, register


@register
class Near52wHigh(Signal):
    """종가가 직전 252거래일 최고가의 pct 이상이면 발생 (기본 95%).

    - 발생은 '상태'가 아니라 '진입 순간'으로 봅니다: 전일에는 미발생, 당일 발생.
    - 검증 전까지 config/signals.json에서 enabled=false로 둡니다.
    """

    id = "NEAR_52W_HIGH"
    name = "52주 고가 근접"
    family = "momentum"
    default_params: dict[str, Any] = {"window": 252, "pct": 0.95}

    def compute(self, df, ctx=None):
        window = int(self.params["window"])
        pct = float(self.params["pct"])
        high_252 = df["high"].rolling(window, min_periods=window).max()
        close = df["close"]
        near = close >= high_252 * pct
        trig = near & ~near.shift(1, fill_value=False).astype(bool)
        value = (close / high_252 - 1) * 100
        return self._result(trig, value, value.map(lambda v: f"고가 대비 {v:+.2f}%" if v == v else ""))
