"""종목 1개 분석 파이프라인: 시그널 계산 → 중복 집계 → 사후 통계 → 신선도 판정.

네트워크와 분리되어 있어 샘플 DataFrame으로 테스트할 수 있습니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd

from src.backtest_stats import stats_table
from src.collectors.base import DataError
from src.config import SignalSetting, Ticker
from src.signals.aggregate import snapshot
from src.signals.base import REGISTRY
from src.timeutil import expected_as_of, is_stale

MIN_BARS = 70  # SMA60 등 워밍업을 고려한 최소 봉 수
REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")
CURRENCY = {"US": "USD", "KR": "KRW"}


@dataclass
class TickerResult:
    ticker: Ticker
    as_of: date
    last_close: float
    currency: str
    stale: bool
    snapshot: dict[str, Any]
    stats: pd.DataFrame
    signal_results: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)


def analyze_ticker(
    ticker: Ticker,
    df: pd.DataFrame,
    settings: dict[str, SignalSetting],
    window: int = 1,
    now: datetime | None = None,
) -> TickerResult:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"필수 컬럼 누락: {missing}")
    if len(df) < MIN_BARS:
        raise DataError(f"데이터 부족: {len(df)}봉 (최소 {MIN_BARS}봉 필요)")

    df = df.sort_index()
    ctx = {"target_price": ticker.target_price}

    results: dict[str, pd.DataFrame] = {}
    families: dict[str, str] = {}
    names: dict[str, str] = {}
    for sid, st in settings.items():
        if not st.enabled:
            continue
        cls = REGISTRY[sid]
        params = {**st.params, **(ticker.overrides.get(sid) or {})}
        results[sid] = cls(params).compute(df, ctx)
        families[sid] = st.family
        names[sid] = cls.name

    if not results:
        raise DataError("활성화된 시그널이 없습니다")

    snap = snapshot(results, families, window=window, names=names)
    as_of = pd.Timestamp(df.index[-1]).date()
    stale = is_stale(as_of, expected_as_of(ticker.market, now))

    return TickerResult(
        ticker=ticker,
        as_of=as_of,
        last_close=float(df["close"].iloc[-1]),
        currency=CURRENCY[ticker.market],
        stale=stale,
        snapshot=snap,
        stats=stats_table(df, results),
        signal_results=results,
    )
