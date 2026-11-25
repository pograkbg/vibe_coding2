"""국내 주식/ETF 일봉 수집 (FinanceDataReader).

확인 필요: FDR이 반환하는 종가가 수정주가인지 실행 환경에서 한 번 검증해야 합니다 (PRD §8.2).
pykrx 보조 어댑터는 2차 이후에 추가합니다.
"""

from __future__ import annotations

from datetime import date

import pandas as pd


def fetch(code: str, start: date, end: date) -> pd.DataFrame:
    import FinanceDataReader as fdr  # 지연 임포트

    return fdr.DataReader(code, start.isoformat(), end.isoformat())
