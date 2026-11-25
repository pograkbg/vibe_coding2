"""시세 수집기 진입점. 시장별 어댑터로 분기하고 캐시를 적용합니다."""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.collectors import kr_fdr, us_yfinance
from src.collectors.base import cached_fetch
from src.config import Ticker


def fetch_ohlcv(ticker: Ticker, start: date, end: date, *, use_cache: bool = True) -> pd.DataFrame:
    """수정주가 기준 일봉 OHLCV를 반환합니다. 실패 시 DataError."""
    if ticker.market == "US":
        fetch = us_yfinance.fetch
    elif ticker.market == "KR":
        fetch = kr_fdr.fetch
    else:
        raise ValueError(f"알 수 없는 market: {ticker.market}")

    key = f"{ticker.market}_{ticker.ticker}_{start:%Y%m%d}"
    return cached_fetch(key, lambda: fetch(ticker.ticker, start, end), use_cache=use_cache)
