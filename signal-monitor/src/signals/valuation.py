"""밸류에이션 시그널. 1차에는 사용자가 설정한 목표가 도달만 포함합니다.

과거 PER/PBR 시계열이 필요한 시그널은 3차 이후에 추가합니다 (PRD §7.2).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.signals.base import Signal, register


@register
class TargetPriceHit(Signal):
    id = "TARGET_PRICE_HIT"
    name = "목표가 도달"
    family = "valuation"
    default_params: dict[str, Any] = {}

    def compute(self, df, ctx=None):
        target = (ctx or {}).get("target_price")
        if target is None or not target > 0:
            empty = pd.Series(False, index=df.index)
            return self._result(empty, pd.Series(float("nan"), index=df.index), pd.Series("", index=df.index))

        close = df["close"]
        trig = close <= float(target)
        value = (close / float(target) - 1) * 100
        note = pd.Series([f"목표가 대비 {v:+.2f}%" for v in value], index=df.index)
        return self._result(trig, value, note)
