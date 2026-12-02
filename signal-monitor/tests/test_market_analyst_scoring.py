"""시장 개요, 애널리스트, 종합평가 점수 테스트 (네트워크 불필요)."""

import pandas as pd
import pytest

from src.analyst import normalize_analyst, yahoo_symbol
from src.market_overview import INDICATORS, build_overview, format_value, quote_from_closes
from src.scoring import WEIGHTS, analyst_part, composite, label_for, market_part, technical_part
from tests.helpers import make_ohlcv


def _recs(strong_buy=0, buy=0, hold=0, sell=0, strong_sell=0):
    return pd.DataFrame(
        [{"period": "0m", "strongBuy": strong_buy, "buy": buy, "hold": hold, "sell": sell, "strongSell": strong_sell}]
    )


# --- 시장 개요 ---------------------------------------------------------------

def test_quote_change_percent_from_last_two_closes():
    closes = pd.Series([100.0, 110.0], index=pd.bdate_range("2026-01-01", periods=2))
    q = quote_from_closes(closes)
    assert q["price"] == 110.0
    assert q["change_pct"] == pytest.approx(10.0)


def test_quote_needs_two_points():
    assert quote_from_closes(pd.Series([100.0])) is None
    assert quote_from_closes(pd.Series([], dtype=float)) is None


def test_build_overview_marks_missing_items_without_failing():
    quotes = {symbol: None for _, _, symbol, _ in INDICATORS}
    quotes["CL=F"] = {"price": 80.0, "change_pct": -1.5}
    groups = build_overview(quotes)
    assert set(groups) == {"유가", "금리", "환율", "주요 선물"}
    wti = groups["유가"][0]
    assert wti["value"] == 80.0
    assert groups["금리"][0]["value"] is None
    assert format_value(None, "usd") == "데이터 없음"


def test_format_value_by_kind():
    assert format_value(1234.5, "krw") == "₩1,234.5"
    assert format_value(4.2, "pct") == "4.20%"
    assert format_value(80.0, "usd") == "$80.00"


# --- 애널리스트 --------------------------------------------------------------

def test_normalize_counts_total_and_upside():
    out = normalize_analyst({"mean": 120.0, "high": 150.0, "low": 90.0}, _recs(buy=3, hold=1), price=100.0)
    assert out["total"] == 4
    assert out["upside_pct"] == pytest.approx(20.0)
    assert out["target_high"] == 150.0


def test_normalize_returns_none_without_any_data():
    assert normalize_analyst(None, None, price=100.0) is None
    assert normalize_analyst({}, pd.DataFrame(), price=100.0) is None


def test_analyst_part_sign_follows_consensus():
    bullish = normalize_analyst(None, _recs(strong_buy=5, buy=5), price=100.0)
    bearish = normalize_analyst(None, _recs(sell=5, strong_sell=5), price=100.0)
    assert analyst_part(bullish)[0] > 0
    assert analyst_part(bearish)[0] < 0


def test_analyst_upside_is_capped_at_100_points():
    huge = normalize_analyst({"mean": 500.0}, None, price=100.0)
    score, _ = analyst_part(huge)
    assert score == pytest.approx(100.0)


def test_analyst_part_none_when_no_data():
    assert analyst_part(None) == (None, [])


def test_yahoo_symbol_uses_ks_suffix_for_korea():
    assert yahoo_symbol("KR", "005930") == "005930.KS"
    assert yahoo_symbol("US", "AAPL") == "AAPL"


# --- 기술 / 시장 항목 -------------------------------------------------------

def test_technical_points_follow_family_balance():
    df = make_ohlcv(300, seed=2)
    score, parts, summary = technical_part(df, {"family_count": 2, "sell_family_count": 1, "matched_count": 2, "sell_matched_count": 1})
    family_part = next(p for p in parts if p["항목"].startswith("시그널 패밀리"))
    assert family_part["점수"] == 25  # (2 - 1) * 25
    assert summary["buy_families"] == 2 and summary["sell_families"] == 1
    assert -100 <= score <= 100


def test_market_part_needs_200_bars():
    short = pd.Series(range(100), dtype=float)
    assert market_part(short) == (None, [])
    assert market_part(None) == (None, [])


def test_market_part_above_200_day_average_is_positive():
    rising = pd.Series([100.0 + i for i in range(260)], dtype=float)
    score, _ = market_part(rising)
    assert score > 0


# --- 종합 점수 --------------------------------------------------------------

def test_composite_renormalizes_when_a_component_is_missing():
    result = composite((50.0, []), (None, []), (30.0, []))
    expected = (50.0 * WEIGHTS["기술"] + 30.0 * WEIGHTS["시장"]) / (WEIGHTS["기술"] + WEIGHTS["시장"])
    assert result["score"] == pytest.approx(round(expected, 1))
    assert result["excluded"] == ["애널리스트"]
    weights = {b["항목"]: b["가중치"] for b in result["breakdown"]}
    assert weights["애널리스트"] == 0.0
    assert weights["기술"] + weights["시장"] == pytest.approx(1.0, abs=0.01)


def test_composite_all_missing_is_neutral():
    result = composite((None, []), (None, []), (None, []))
    assert result["score"] == 0.0
    assert result["label"] == "중립"


@pytest.mark.parametrize(
    "score, label",
    [(60, "긍정 (강함)"), (20, "약한 긍정"), (0, "중립"), (-20, "약한 부정"), (-60, "부정 (강함)")],
)
def test_label_thresholds(score, label):
    assert label_for(score) == label
