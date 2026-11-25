"""조합 시그널: 최근 N거래일 안에 RSI 과매도가 있었고, 오늘 MACD 상향 돌파가 발생한 경우.

상태(state) 방식입니다. 두 조건의 발생일이 같을 필요는 없고, 과매도 이후 반등 확인으로 MACD 돌파를 봅니다.
모든 계산은 과거 데이터만 사용합니다 (rolling은 뒤쪽 방향으로만 봅니다).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.signals.base import Signal, register
from src.signals.price import MacdBullCross, rsi


@register
class ComboRsiMacd(Signal):
    id = "COMBO_RSI_MACD"
    name = "RSI 과매도 후 MACD 상향돌파"
    family = "momentum"
    default_params: dict[str, Any] = {
        "rsi_period": 14,
        "rsi_threshold": 35,  # 시뮬레이션(scripts/simulate_combo.py) 기준 선택값
        "lookback": 5,
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_signal": 9,
    }

    def compute(self, df, ctx=None):
        lookback = int(self.params["lookback"])
        r = rsi(df["close"], int(self.params["rsi_period"]))
        oversold = (r < float(self.params["rsi_threshold"])).astype(float)
        recent_oversold = oversold.rolling(lookback, min_periods=1).max().astype(bool)

        macd_params = {
            "fast": self.params["macd_fast"],
            "slow": self.params["macd_slow"],
            "signal": self.params["macd_signal"],
        }
        macd_out = MacdBullCross(macd_params).compute(df)
        trig = recent_oversold & macd_out["triggered"]

        r_min = r.rolling(lookback, min_periods=1).min()
        note = pd.Series(
            [
                f"과매도 RSI {rm:.1f} → MACD-Sig {mv:+.2f}" if t else ""
                for rm, mv, t in zip(r_min, macd_out["value"], trig)
            ],
            index=df.index,
        )
        return self._result(trig, macd_out["value"], note)
