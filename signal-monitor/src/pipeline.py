"""종목 1개 분석 파이프라인: (프로파일에 따른 봉 변환) → 시그널 계산 → 매수·매도 집계 → 사후 통계 → 신선도 판정.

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
from src.settings_loader import DEFAULT_PROFILES, Profile
from src.signals.aggregate import snapshot
from src.signals.base import REGISTRY
from src.timeutil import expected_as_of, is_stale, now_kst

MIN_BARS = 70  # SMA60 등 워밍업을 고려한 최소 봉 수 (주봉이면 70주)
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
    profile: str = "short"
    horizons: tuple[int, ...] = (5, 10)
    sell_active: bool = False  # 이 실행에서 매도 시그널이 계산되었는지 (sell_scope + held)


def to_weekly(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """일봉을 주봉으로 리샘플링합니다. 진행 중인 주(금요일 장 마감 전)는 제외합니다 (PRD v2 §9.4)."""
    weekly = df.resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    weekly = weekly.dropna(subset=["close"])
    today = (now or now_kst()).date()
    if today.weekday() < 4 and len(weekly):  # 월~목: 이번 주 봉은 아직 확정되지 않음
        this_friday = today.toordinal() + (4 - today.weekday())
        if weekly.index[-1].date().toordinal() >= this_friday:
            weekly = weekly.iloc[:-1]
    return weekly


def analyze_ticker(
    ticker: Ticker,
    df: pd.DataFrame,
    settings: dict[str, SignalSetting],
    window: int | None = None,
    now: datetime | None = None,
    profile: Profile | None = None,
    sell_scope: str = "held_only",
    round_trip_cost_pct: float = 0.0,
) -> TickerResult:
    profile = profile or DEFAULT_PROFILES["short"]
    window = profile.window_days if window is None else window

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"필수 컬럼 누락: {missing}")

    df = df.sort_index()
    daily_last_close = float(df["close"].iloc[-1])
    as_of = pd.Timestamp(df.index[-1]).date()

    bars = to_weekly(df, now) if profile.bar == "weekly" else df
    if len(bars) < MIN_BARS:
        raise DataError(f"데이터 부족: {len(bars)}봉 (최소 {MIN_BARS}봉 필요, 봉 단위 {profile.bar})")

    sell_active = sell_scope == "all" or (sell_scope == "held_only" and ticker.held)
    ctx = {
        "target_price": ticker.target_price,
        "entry_price": ticker.entry_price,
        "entry_date": ticker.entry_date,
        "take_profit_price": ticker.take_profit_price,
    }

    results: dict[str, pd.DataFrame] = {}
    families: dict[str, str] = {}
    directions: dict[str, str] = {}
    names: dict[str, str] = {}
    for sid, st in settings.items():
        if not st.enabled:
            continue
        cls = REGISTRY[sid]
        if cls.direction == "sell" and not sell_active:
            continue  # 매도 범위 밖 종목은 매도 시그널을 계산하지 않음
        # 우선순위: 시그널 기본값 < 프로파일 < 종목 overrides
        params = {**st.params, **profile.signal_params.get(sid, {}), **(ticker.overrides.get(sid) or {})}
        results[sid] = cls(params).compute(bars, ctx)
        families[sid] = st.family
        directions[sid] = cls.direction
        names[sid] = cls.name

    if not results:
        raise DataError("활성화된 시그널이 없습니다")

    snap = snapshot(results, families, window=window, names=names, directions=directions)
    stale = is_stale(as_of, expected_as_of(ticker.market, now))

    return TickerResult(
        ticker=ticker,
        as_of=as_of,
        last_close=daily_last_close,
        currency=CURRENCY[ticker.market],
        stale=stale,
        snapshot=snap,
        stats=stats_table(
            bars,
            results,
            horizons=profile.horizons,
            directions=directions,
            round_trip_cost_pct=round_trip_cost_pct,
        ),
        signal_results=results,
        profile=profile.name,
        horizons=profile.horizons,
        sell_active=sell_active,
    )
