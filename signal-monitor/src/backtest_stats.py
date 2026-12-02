"""시그널별 사후 수익률 통계와 기준선 비교 (PRD v2 §7).

- 진입 가정: 시그널 발생 봉의 종가에 매수/매도 (체결, 슬리피지는 round_trip_cost_pct에 포함)
- 기준: 발생 후 h거래일 뒤 종가 대비 수익률
- 기준선(baseline): 같은 종목의 전체 날짜에서 h거래일 뒤 수익률의 평균·상승 비율
- 초과수익(excess_pct):
    매수: 시그널 평균 − 기준선 평균
    매도: −(시그널 평균 − 기준선 평균)  = 회피 수익률 (양수일수록 팔아서 손실을 피함)
- 순초과수익(net_excess_pct): 초과수익 − 왕복 비용 (round_trip_cost_pct, %)
- 홀드아웃: 시계열 뒤쪽 holdout_frac 구간에서 같은 계산을 다시 수행. holdout_ok = 홀드아웃 순초과수익 > 0
- 발생 후 데이터가 부족한 최근 구간은 계산에서 제외합니다.
- 표본이 min_sample 미만이면 small_sample=True로 표시합니다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (5, 20)
MIN_SAMPLE = 30
HOLDOUT_FRAC = 0.3

COLUMNS = [
    "signal_id",
    "direction",
    "horizon_days",
    "n",
    "mean_pct",
    "median_pct",
    "win_rate_pct",
    "baseline_win_rate_pct",
    "win_rate_diff_pp",
    "baseline_mean_pct",
    "excess_pct",
    "net_excess_pct",
    "holdout_net_excess_pct",
    "holdout_ok",
    "small_sample",
]


def _mean_or_nan(s: pd.Series) -> float:
    return float(s.mean() * 100) if len(s) else np.nan


def stats_table(
    df: pd.DataFrame,
    results: dict[str, pd.DataFrame],
    horizons: tuple[int, ...] = HORIZONS,
    min_sample: int = MIN_SAMPLE,
    directions: dict[str, str] | None = None,
    round_trip_cost_pct: float = 0.0,
    holdout_frac: float = HOLDOUT_FRAC,
) -> pd.DataFrame:
    directions = directions or {}
    close = df["close"].astype(float)
    n_bars = len(close)
    split = int(n_bars * (1 - holdout_frac))
    in_holdout = pd.Series(np.arange(n_bars) >= split, index=close.index)

    baseline_win: dict[int, float] = {}
    baseline_mean: dict[int, float] = {}
    forward: dict[int, pd.Series] = {}
    for h in horizons:
        fwd = close.shift(-h) / close - 1.0
        forward[h] = fwd
        valid = fwd.dropna()
        baseline_win[h] = float((valid > 0).mean() * 100) if len(valid) else np.nan
        baseline_mean[h] = _mean_or_nan(valid)

    rows: list[dict] = []
    for sid, r in results.items():
        direction = directions.get(sid, "buy")
        sign = 1.0 if direction == "buy" else -1.0
        trig = r["triggered"].astype(bool)
        for h in horizons:
            fwd = forward[h]
            usable = trig & fwd.notna()
            vals = fwd[usable]
            n = int(vals.size)
            win = float((vals > 0).mean() * 100) if n else np.nan
            mean_pct = _mean_or_nan(vals)

            excess = sign * (mean_pct - baseline_mean[h]) if n else np.nan
            net = excess - round_trip_cost_pct if n else np.nan

            hold_vals = fwd[usable & in_holdout]
            hold_excess = (
                sign * (_mean_or_nan(hold_vals) - baseline_mean[h]) if len(hold_vals) else np.nan
            )
            hold_net = hold_excess - round_trip_cost_pct if len(hold_vals) else np.nan

            rows.append(
                {
                    "signal_id": sid,
                    "direction": direction,
                    "horizon_days": h,
                    "n": n,
                    "mean_pct": mean_pct,
                    "median_pct": float(vals.median() * 100) if n else np.nan,
                    "win_rate_pct": win,
                    "baseline_win_rate_pct": baseline_win[h],
                    "win_rate_diff_pp": win - baseline_win[h] if n else np.nan,
                    "baseline_mean_pct": baseline_mean[h],
                    "excess_pct": excess,
                    "net_excess_pct": net,
                    "holdout_net_excess_pct": hold_net,
                    "holdout_ok": bool(hold_net > 0) if len(hold_vals) and not np.isnan(hold_net) else False,
                    "small_sample": n < min_sample,
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)
