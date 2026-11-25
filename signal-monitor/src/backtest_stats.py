"""시그널별 사후 수익률 통계와 기준선 비교.

- 진입 가정: 시그널 발생 봉의 종가에 매수 (체결 가능성, 슬리피지, 수수료 미반영)
- 기준: 발생 후 h거래일 뒤 종가 대비 수익률
- 기준선(baseline): 같은 종목의 전체 날짜에서 h거래일 뒤 상승한 비율.
  시그널 승률이 기준선보다 높아야 "확률을 높인다"고 말할 수 있습니다.
- 발생 후 데이터가 부족한 최근 구간은 계산에서 제외합니다.
- 표본이 MIN_SAMPLE 미만이면 small_sample=True로 표시합니다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (5, 20)
MIN_SAMPLE = 30

COLUMNS = [
    "signal_id",
    "horizon_days",
    "n",
    "mean_pct",
    "median_pct",
    "win_rate_pct",
    "baseline_win_rate_pct",
    "win_rate_diff_pp",
    "small_sample",
]


def stats_table(
    df: pd.DataFrame,
    results: dict[str, pd.DataFrame],
    horizons: tuple[int, ...] = HORIZONS,
    min_sample: int = MIN_SAMPLE,
) -> pd.DataFrame:
    close = df["close"].astype(float)

    baseline: dict[int, float] = {}
    forward: dict[int, pd.Series] = {}
    for h in horizons:
        fwd = close.shift(-h) / close - 1.0
        forward[h] = fwd
        valid = fwd.dropna()
        baseline[h] = float((valid > 0).mean() * 100) if len(valid) else np.nan

    rows: list[dict] = []
    for sid, r in results.items():
        trig = r["triggered"].astype(bool)
        for h in horizons:
            fwd = forward[h]
            vals = fwd[trig & fwd.notna()]
            n = int(vals.size)
            win = float((vals > 0).mean() * 100) if n else np.nan
            rows.append(
                {
                    "signal_id": sid,
                    "horizon_days": h,
                    "n": n,
                    "mean_pct": float(vals.mean() * 100) if n else np.nan,
                    "median_pct": float(vals.median() * 100) if n else np.nan,
                    "win_rate_pct": win,
                    "baseline_win_rate_pct": baseline[h],
                    "win_rate_diff_pp": win - baseline[h] if n else np.nan,
                    "small_sample": n < min_sample,
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)
