"""미국 주식/ETF 일봉 수집 (yfinance, 비공식 데이터 소스)."""

from __future__ import annotations

from datetime import date

import pandas as pd


def fetch(ticker: str, start: date, end: date) -> pd.DataFrame:
    import yfinance as yf  # 지연 임포트: 테스트 시 네트워크 모듈 로딩을 피합니다

    raw = yf.download(
        ticker,
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=True,  # 수정주가 (배당·액면분할 반영)
        progress=False,
        actions=False,
    )
    return raw
