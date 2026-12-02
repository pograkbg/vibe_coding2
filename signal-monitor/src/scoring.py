"""종합평가 점수 (점수형, 참고용).

세 항목을 -100 ~ +100 점수로 만들고 가중 평균합니다.
- 기술: 시그널 패밀리 수(매수−매도), 종가와 이동평균 위치, RSI 과열·과매도
- 애널리스트: 추천 분포(강력매수~강력매도)와 평균 목표가 상승 여력 (데이터가 없으면 제외)
- 시장: 지수 종가의 200일선 위·아래, 20일 추세 (데이터가 없으면 제외)

가중치와 배점은 임의로 정한 값입니다. 과거 성과로 검증되기 전까지는 참고용으로만 사용합니다.
제외된 항목이 있으면 남은 항목의 가중치를 비례 배분합니다.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.signals.price import rsi

WEIGHTS = {"기술": 0.5, "애널리스트": 0.3, "시장": 0.2}
FAMILY_POINTS = 25  # 매수/매도 패밀리 1개당
MA_POINTS = 15  # 종가 vs SMA20
TREND_POINTS = 10  # SMA20 vs SMA60
RSI_POINTS = 10  # RSI 과열·과매도
ANALYST_CONSENSUS_WEIGHT = 0.6
ANALYST_UPSIDE_WEIGHT = 0.4
UPSIDE_CAP = 30.0  # 상승 여력은 ±30%에서 포화


def _clip(value: float, low: float = -100.0, high: float = 100.0) -> float:
    return float(max(low, min(high, value)))


def _last(series: pd.Series) -> float | None:
    s = series.dropna()
    return float(s.iloc[-1]) if len(s) else None


def technical_part(df: pd.DataFrame, snapshot: dict[str, Any]) -> tuple[float | None, list[dict[str, Any]], dict[str, Any]]:
    """기술 항목 점수, 산출 내역, 요약 값을 반환합니다."""
    close = df["close"].astype(float)
    sma20 = close.rolling(20).mean()
    sma60 = close.rolling(60).mean()
    r = rsi(close, 14)

    last_close = _last(close)
    last_sma20 = _last(sma20)
    last_sma60 = _last(sma60)
    last_rsi = _last(r)

    buy_f = int(snapshot.get("family_count", 0))
    sell_f = int(snapshot.get("sell_family_count", 0))
    parts: list[dict[str, Any]] = []
    score = 0.0

    p = (buy_f - sell_f) * FAMILY_POINTS
    score += p
    parts.append({"항목": "시그널 패밀리 (매수 - 매도)", "값": f"{buy_f} - {sell_f}", "점수": p})

    if last_close is not None and last_sma20 is not None:
        p = MA_POINTS if last_close > last_sma20 else -MA_POINTS
        score += p
        parts.append({"항목": "종가 vs 20일선", "값": "위" if p > 0 else "아래", "점수": p})

    if last_sma20 is not None and last_sma60 is not None:
        p = TREND_POINTS if last_sma20 > last_sma60 else -TREND_POINTS
        score += p
        parts.append({"항목": "20일선 vs 60일선", "값": "위" if p > 0 else "아래", "점수": p})

    if last_rsi is not None:
        if last_rsi > 70:
            p = -RSI_POINTS
            tag = "과열"
        elif last_rsi < 30:
            p = RSI_POINTS
            tag = "과매도"
        else:
            p = 0
            tag = "중립 구간"
        score += p
        parts.append({"항목": "RSI(14) 구간", "값": f"{last_rsi:.1f} ({tag})", "점수": p})

    summary = {
        "buy_families": buy_f,
        "sell_families": sell_f,
        "buy_signals": int(snapshot.get("matched_count", 0)),
        "sell_signals": int(snapshot.get("sell_matched_count", 0)),
        "close": last_close,
        "sma20": last_sma20,
        "sma60": last_sma60,
        "rsi": last_rsi,
    }
    return _clip(score), parts, summary


def analyst_part(analyst: dict[str, Any] | None) -> tuple[float | None, list[dict[str, Any]]]:
    """애널리스트 항목 점수. 데이터가 없으면 None."""
    if not analyst:
        return None, []
    parts: list[dict[str, Any]] = []
    components: list[tuple[float, float]] = []  # (점수, 가중치)

    counts = analyst.get("counts")
    total = analyst.get("total", 0)
    if counts and total > 0:
        net = 2 * counts["strongBuy"] + counts["buy"] - counts["sell"] - 2 * counts["strongSell"]
        consensus = _clip(net / (2 * total) * 100)
        components.append((consensus, ANALYST_CONSENSUS_WEIGHT))
        dist = f"강매수 {counts['strongBuy']} · 매수 {counts['buy']} · 보유 {counts['hold']} · 매도 {counts['sell']} · 강매도 {counts['strongSell']}"
        parts.append({"항목": "추천 분포 (순 추천 비율)", "값": dist, "점수": round(consensus, 1)})

    upside = analyst.get("upside_pct")
    if upside is not None:
        up_score = _clip(upside / UPSIDE_CAP * 100)
        components.append((up_score, ANALYST_UPSIDE_WEIGHT))
        parts.append({"항목": "평균 목표가 상승 여력", "값": f"{upside:+.1f}%", "점수": round(up_score, 1)})

    if not components:
        return None, parts
    weight_sum = sum(w for _, w in components)
    score = sum(s * w for s, w in components) / weight_sum
    return _clip(score), parts


def market_part(index_close: pd.Series | None) -> tuple[float | None, list[dict[str, Any]]]:
    """시장 항목 점수: 지수가 200일선 위인지, 20일 추세가 양수인지."""
    if index_close is None:
        return None, []
    close = index_close.dropna().astype(float)
    if len(close) < 200:
        return None, []
    parts: list[dict[str, Any]] = []
    score = 0.0

    sma200 = close.rolling(200).mean().iloc[-1]
    p = 60 if close.iloc[-1] > sma200 else -60
    score += p
    parts.append({"항목": "지수 vs 200일선", "값": "위" if p > 0 else "아래", "점수": p})

    ret20 = (close.iloc[-1] / close.iloc[-21] - 1) * 100 if len(close) > 21 else None
    if ret20 is not None:
        p = 40 if ret20 > 0 else -40
        score += p
        parts.append({"항목": "지수 20일 수익률", "값": f"{ret20:+.1f}%", "점수": p})
    return _clip(score), parts


def label_for(score: float) -> str:
    if score >= 40:
        return "긍정 (강함)"
    if score >= 15:
        return "약한 긍정"
    if score > -15:
        return "중립"
    if score > -40:
        return "약한 부정"
    return "부정 (강함)"


def composite(
    tech: tuple[float | None, list[dict[str, Any]]],
    analyst: tuple[float | None, list[dict[str, Any]]],
    market: tuple[float | None, list[dict[str, Any]]],
) -> dict[str, Any]:
    """세 항목을 가중 평균합니다. 데이터가 없는 항목은 제외하고 가중치를 재배분합니다."""
    items = {"기술": tech, "애널리스트": analyst, "시장": market}
    used = {k: (score, parts) for k, (score, parts) in items.items() if score is not None}
    weight_sum = sum(WEIGHTS[k] for k in used)
    total = sum(score * WEIGHTS[k] for k, (score, _) in used.items()) / weight_sum if weight_sum else 0.0

    breakdown = []
    for name in items:
        score, parts = items[name]
        breakdown.append(
            {
                "항목": name,
                "점수": None if score is None else round(score, 1),
                "가중치": round(WEIGHTS[name] / weight_sum, 3) if name in used else 0.0,
                "세부": parts,
            }
        )
    return {
        "score": round(total, 1),
        "label": label_for(total),
        "breakdown": breakdown,
        "excluded": [k for k in items if k not in used],
    }


def index_symbol(market: str) -> str:
    """시장 판단에 쓰는 지수: 국내는 코스피, 미국은 S&P500 ETF(SPY)."""
    return "^KS11" if market == "KR" else "SPY"
