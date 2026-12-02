"""상단 시장 개요: 유가, 금리, 환율, 주요 선물 (Yahoo Finance via yfinance, 참고용).

- 시세는 지연될 수 있습니다. 화면에 기준 시각을 함께 표시합니다.
- 항목별로 실패를 따로 처리합니다. 한 항목이 실패해도 나머지는 표시합니다.
- 네트워크 호출은 fetch_quote 한 곳에만 있고, build_overview는 순수 함수라 테스트가 가능합니다.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# (그룹, 표시 이름, Yahoo 심볼, 값 형식)
# 형식: usd=달러, krw=원, pct=금리(%), idx=지수, 금리는 Yahoo가 %로 제공
INDICATORS: list[tuple[str, str, str, str]] = [
    ("유가", "WTI", "CL=F", "usd"),
    ("유가", "브렌트", "BZ=F", "usd"),
    ("금리", "미 10년물", "^TNX", "pct"),
    ("금리", "미 3개월물", "^IRX", "pct"),
    ("환율", "원/달러", "KRW=X", "krw"),
    ("환율", "달러 인덱스", "DX-Y.NYB", "idx"),
    ("주요 선물", "S&P500", "ES=F", "idx"),
    ("주요 선물", "나스닥100", "NQ=F", "idx"),
    ("주요 선물", "다우", "YM=F", "idx"),
    ("주요 선물", "금", "GC=F", "usd"),
    ("주요 선물", "VIX", "^VIX", "idx"),
]


def quote_from_closes(closes: pd.Series) -> dict[str, Any] | None:
    """종가 시계열에서 최신 가격과 전일 대비 등락률을 계산합니다. 2개 미만이면 None."""
    closes = closes.dropna()
    if len(closes) < 2:
        return None
    last, prev = float(closes.iloc[-1]), float(closes.iloc[-2])
    if prev == 0:
        return None
    return {
        "price": last,
        "change_pct": (last / prev - 1) * 100,
        "as_of": pd.Timestamp(closes.index[-1]).date(),
    }


def fetch_quote(symbol: str) -> dict[str, Any] | None:
    """Yahoo Finance에서 최근 종가를 가져옵니다. 실패하면 None (로그만 남김)."""
    import yfinance as yf

    try:
        hist = yf.Ticker(symbol).history(period="10d", auto_adjust=False)
    except Exception as exc:  # 네트워크·스키마 변화에 대한 항목 단위 격리
        logger.warning("시장 지표 조회 실패: %s (%s)", symbol, exc)
        return None
    if hist is None or hist.empty or "Close" not in hist:
        return None
    return quote_from_closes(hist["Close"])


def fetch_index_closes(symbol: str) -> pd.Series | None:
    """시장 판단용 지수 종가(약 2년). 실패하면 None."""
    import yfinance as yf

    try:
        hist = yf.Ticker(symbol).history(period="2y", auto_adjust=False)
    except Exception as exc:
        logger.warning("지수 조회 실패: %s (%s)", symbol, exc)
        return None
    if hist is None or hist.empty or "Close" not in hist:
        return None
    return hist["Close"].dropna()


def fetch_overview(fetch=fetch_quote) -> dict[str, dict[str, Any] | None]:
    """모든 지표의 시세를 가져와 심볼별로 반환합니다. fetch는 테스트에서 바꿔 끼울 수 있습니다."""
    return {symbol: fetch(symbol) for _, _, symbol, _ in INDICATORS}


def build_overview(quotes: dict[str, dict[str, Any] | None]) -> dict[str, list[dict[str, Any]]]:
    """그룹별 표시 행을 만듭니다. 시세가 없는 항목은 value=None으로 둡니다."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for group, label, symbol, kind in INDICATORS:
        q = quotes.get(symbol)
        groups.setdefault(group, []).append(
            {
                "label": label,
                "symbol": symbol,
                "kind": kind,
                "value": q["price"] if q else None,
                "change_pct": q["change_pct"] if q else None,
            }
        )
    return groups


FLAT_THRESHOLD_PCT = 0.05  # 이 범위 안의 등락은 보합으로 봅니다 (%)

# 국내 관례: 상승은 빨강, 하락은 파랑 (차트 색과 동일)
DIRECTION_STYLE = {
    "up": ("▲", "상승", "#d62728"),
    "flat": ("─", "보합", "#667085"),
    "down": ("▼", "하락", "#1f77b4"),
    "none": ("", "데이터 없음", "#98a2b3"),
}


def direction(change_pct: float | None, threshold: float = FLAT_THRESHOLD_PCT) -> str:
    """등락률로 방향을 판정합니다: up / flat / down / none(데이터 없음)."""
    if change_pct is None:
        return "none"
    if change_pct > threshold:
        return "up"
    if change_pct < -threshold:
        return "down"
    return "flat"


def format_value(value: float | None, kind: str) -> str:
    if value is None:
        return "데이터 없음"
    if kind == "krw":
        return f"₩{value:,.1f}"
    if kind == "pct":
        return f"{value:.2f}%"
    if kind == "usd":
        return f"${value:,.2f}"
    return f"{value:,.2f}"
