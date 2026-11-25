"""시간대, 기준 시점(as_of), 데이터 신선도 계산.

- 내부 기준 시간대: Asia/Seoul
- 국내(KR): 15:30 장 마감 이후에는 당일 봉이 기준, 그 전에는 직전 거래일 봉이 기준
- 미국(US): 한국 시간 아침 실행을 가정하여 직전 날짜 기준 (전일 뉴욕장 종가)
- 휴장일 데이터는 알 수 없으므로, 신선도 판정은 '영업일 2일 이상 지연'으로 근사합니다.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np

KST = ZoneInfo("Asia/Seoul")
KR_CLOSE_TIME = time(15, 30)
MAX_LAG_BUSINESS_DAYS = 2


def now_kst() -> datetime:
    return datetime.now(KST)


def last_weekday_on_or_before(d: date) -> date:
    while d.weekday() >= 5:  # 토(5), 일(6)
        d -= timedelta(days=1)
    return d


def expected_as_of(market: str, now: datetime | None = None) -> date:
    """해당 시장에서 현재 시점에 기대되는 마지막 확정 봉의 날짜."""
    now = now or now_kst()
    if now.tzinfo is None:
        now = now.replace(tzinfo=KST)
    now_local = now.astimezone(KST)
    today = now_local.date()

    if market == "KR":
        if today.weekday() < 5 and now_local.time() >= KR_CLOSE_TIME:
            return today
        return last_weekday_on_or_before(today - timedelta(days=1))
    if market == "US":
        return last_weekday_on_or_before(today - timedelta(days=1))
    raise ValueError(f"알 수 없는 market: {market}")


def is_stale(as_of: date, expected: date, max_lag: int = MAX_LAG_BUSINESS_DAYS) -> bool:
    """기대 기준일보다 영업일 기준으로 max_lag 이상 뒤처졌는지 여부."""
    lag = int(np.busday_count(np.datetime64(as_of.isoformat()), np.datetime64(expected.isoformat())))
    return lag > max_lag
