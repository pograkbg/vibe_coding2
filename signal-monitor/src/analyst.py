"""애널리스트 등급과 목표가 (Yahoo Finance via yfinance, 참고용).

- 미국 종목 위주로 데이터가 있습니다. 국내 종목은 Yahoo의 '.KS' 심볼로 조회하며, 데이터가 없을 수 있습니다.
- Yahoo 데이터는 비공식이라 형식이 바뀌거나 비어 있을 수 있습니다. 모든 값은 없을 수 있다고 가정합니다.
- normalize_analyst는 순수 함수라 네트워크 없이 테스트할 수 있습니다.
"""

from __future__ import annotations

import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

RATING_KEYS = ("strongBuy", "buy", "hold", "sell", "strongSell")


def yahoo_symbol(market: str, code: str) -> str:
    return f"{code}.KS" if market == "KR" else code


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def normalize_analyst(
    targets: dict[str, Any] | None,
    recs: Any,
    price: float | None,
) -> dict[str, Any] | None:
    """목표가 dict와 추천 DataFrame(또는 None)을 표준 형태로 바꿉니다. 둘 다 없으면 None.

    반환 형식:
      counts: {strongBuy, buy, hold, sell, strongSell} (최근 기간 기준)
      total: 의견 수
      target_mean / target_high / target_low: 목표가
      upside_pct: 평균 목표가 대비 현재가 상승 여력(%)
    """
    counts: dict[str, int] | None = None
    if recs is not None and hasattr(recs, "empty") and not recs.empty:
        row = recs.iloc[0]  # 첫 행이 최근 기간(0m)
        counts = {k: int(_num(row.get(k)) or 0) for k in RATING_KEYS}
    total = sum(counts.values()) if counts else 0

    t = targets or {}
    target_mean = _num(t.get("mean"))
    target_high = _num(t.get("high"))
    target_low = _num(t.get("low"))

    if total == 0 and target_mean is None:
        return None

    upside = None
    if target_mean is not None and price:
        upside = (target_mean / price - 1) * 100

    return {
        "counts": counts,
        "total": total,
        "target_mean": target_mean,
        "target_high": target_high,
        "target_low": target_low,
        "upside_pct": upside,
    }


def fetch_analyst_raw(symbol: str) -> dict[str, Any]:
    """Yahoo 원본 데이터(목표가 dict, 추천 DataFrame)를 가져옵니다. 실패한 부분은 None.

    현재가와의 결합(상승 여력 계산)은 normalize_analyst에서 하므로, 캐시 키는 심볼만으로 충분합니다.
    """
    import yfinance as yf

    targets: Any = None
    recs: Any = None
    try:
        tk = yf.Ticker(symbol)
    except Exception as exc:
        logger.warning("애널리스트 조회 실패: %s (%s)", symbol, exc)
        return {"targets": None, "recs": None}
    try:
        targets = tk.analyst_price_targets
    except Exception:  # 목표가 데이터가 없는 종목은 예외가 날 수 있음
        targets = None
    try:
        recs = tk.recommendations
    except Exception:
        recs = None
    return {"targets": targets if isinstance(targets, dict) else None, "recs": recs}
