"""시장 개요와 애널리스트 정규화 테스트 (네트워크 불필요)."""

import pandas as pd
import pytest

from src.analyst import normalize_analyst, yahoo_symbol
from src.market_overview import INDICATORS, build_overview, format_value, quote_from_closes


def _recs(strong_buy=0, buy=0, hold=0, sell=0, strong_sell=0):
    return pd.DataFrame(
        [{"period": "0m", "strongBuy": strong_buy, "buy": buy, "hold": hold, "sell": sell, "strongSell": strong_sell}]
    )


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
    assert groups["유가"][0]["value"] == 80.0
    assert groups["금리"][0]["value"] is None
    assert format_value(None, "usd") == "데이터 없음"


def test_format_value_by_kind():
    assert format_value(1234.5, "krw") == "₩1,234.5"
    assert format_value(4.2, "pct") == "4.20%"
    assert format_value(80.0, "usd") == "$80.00"


def test_normalize_counts_total_and_upside():
    out = normalize_analyst({"mean": 120.0, "high": 150.0, "low": 90.0}, _recs(buy=3, hold=1), price=100.0)
    assert out["total"] == 4
    assert out["upside_pct"] == pytest.approx(20.0)
    assert out["target_high"] == 150.0


def test_normalize_returns_none_without_any_data():
    assert normalize_analyst(None, None, price=100.0) is None
    assert normalize_analyst({}, pd.DataFrame(), price=100.0) is None


def test_yahoo_symbol_uses_ks_suffix_for_korea():
    assert yahoo_symbol("KR", "005930") == "005930.KS"
    assert yahoo_symbol("US", "AAPL") == "AAPL"
