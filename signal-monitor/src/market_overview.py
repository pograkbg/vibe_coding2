"""상단 시장 개요: 유가, 금리, 환율, 주요 선물 (Yahoo Finance via yfinance, 참고용).

- 시세는 지연될 수 있습니다. 화면에 기준 시각을 함께 표시합니다.
- 항목별로 실패를 따로 처리합니다. 한 항목이 실패해도 나머지는 표시합니다.
- 네트워크 호출은 fetch_quote 한 곳에만 있고, build_overview는 순수 함수라 테스트가 가능합니다.
"""

from __future__ import annotations

import html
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
        "change": last - prev,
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
                "change": q.get("change") if q else None,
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


def _fmt_change(change: float | None, kind: str) -> str:
    """등락폭: 금리는 %p, 나머지는 값 그대로. 부호를 붙입니다."""
    if change is None:
        return "-"
    if kind == "pct":
        return f"{change:+.2f}%p"
    if kind == "krw":
        return f"{change:+,.1f}"
    return f"{change:+,.2f}"


def indicator_tile_html(row: dict[str, Any]) -> str:
    """지표 한 칸: 이름(작게), 현재값(크게), 등락폭과 등락률(상승 빨강, 하락 파랑, 보합 회색)."""
    d = direction(row["change_pct"])
    _, _, color = DIRECTION_STYLE[d]
    value = html.escape(format_value(row["value"], row["kind"]))
    if row["change_pct"] is None:
        chg = "-"
    else:
        chg = f"{html.escape(_fmt_change(row.get('change'), row['kind']))} ({row['change_pct']:+.2f}%)"
    return (
        "<div class='mk-tile'>"
        f"<div class='mk-name'>{html.escape(row['label'])}</div>"
        f"<div class='mk-val'>{value}</div>"
        f"<div class='mk-chg' style='color:{color}'>{chg}</div>"
        "</div>"
    )


def group_table_html(group: str, rows: list[dict[str, Any]]) -> str:
    """인베스팅닷컴 스타일의 그룹 표: 항목 / 현재가 / 등락 / 등락률 / 방향.

    상승은 빨강, 하락은 파랑, 보합은 회색입니다 (국내 관례).
    """
    head = (
        "<tr style='background:#f2f4f7;color:#475467;font-size:11px;'>"
        "<th align='left' style='padding:4px 6px;'>항목</th>"
        "<th align='right' style='padding:4px 6px;'>현재가</th>"
        "<th align='right' style='padding:4px 6px;'>등락</th>"
        "<th align='right' style='padding:4px 6px;'>등락률</th></tr>"
    )
    body = []
    for row in rows:
        d = direction(row["change_pct"])
        arrow, word, color = DIRECTION_STYLE[d]
        pct = f"{row['change_pct']:+.2f}%" if row["change_pct"] is not None else "-"
        body.append(
            "<tr style='border-bottom:1px solid #eaecf0;'>"
            f"<td style='padding:4px 6px;'>{html.escape(row['label'])}</td>"
            f"<td align='right' style='padding:4px 6px;font-weight:600;'>{html.escape(format_value(row['value'], row['kind']))}</td>"
            f"<td align='right' style='padding:4px 6px;color:{color};'>{html.escape(_fmt_change(row.get('change'), row['kind']))}</td>"
            f"<td align='right' style='padding:4px 6px;color:{color};font-weight:600;'>"
            f"{arrow} {html.escape(pct)}</td></tr>"
        )
    return (
        f"<div style='font-size:13px;font-weight:700;margin:2px 0 4px 0;'>{html.escape(group)}</div>"
        "<table style='width:100%;border-collapse:collapse;font-size:12px;'>"
        f"<thead>{head}</thead><tbody>{''.join(body)}</tbody></table>"
    )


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
