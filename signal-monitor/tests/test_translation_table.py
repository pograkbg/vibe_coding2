"""뉴스 번역(가짜 번역기 사용)과 시장 지표 표 HTML 테스트 (네트워크 불필요)."""

import pandas as pd

from src.market_overview import group_table_html, quote_from_closes
from src.news import is_korean, translate_titles


def test_korean_titles_are_not_translated():
    calls = []

    def fake(text):
        calls.append(text)
        return "번역"

    out = translate_titles(["이미 한국어 제목"], translate=fake)
    assert out == ["이미 한국어 제목"]
    assert calls == []


def test_english_titles_are_translated():
    out = translate_titles(["Apple hits record"], translate=lambda t: "애플, 사상 최고치")
    assert out == ["애플, 사상 최고치"]


def test_translation_failure_keeps_original():
    def broken(text):
        raise RuntimeError("서비스 응답 없음")

    out = translate_titles(["Original title"], translate=broken)
    assert out == ["Original title"]


def test_is_korean_detects_hangul():
    assert is_korean("삼성전자 실적")
    assert not is_korean("Samsung earnings")


def test_quote_contains_absolute_change():
    closes = pd.Series([100.0, 105.0])
    q = quote_from_closes(closes)
    assert q["change"] == 5.0
    assert round(q["change_pct"], 2) == 5.0


def test_group_table_shows_direction_color_and_escapes_labels():
    rows = [
        {"label": "<script>x</script>", "value": 80.0, "kind": "usd", "change": 1.2, "change_pct": 1.5},
        {"label": "WTI", "value": 79.0, "kind": "usd", "change": -0.9, "change_pct": -1.1},
        {"label": "보합 예", "value": 100.0, "kind": "idx", "change": 0.0, "change_pct": 0.0},
    ]
    out = group_table_html("유가", rows)
    assert "<script>" not in out  # 이스케이프 확인
    assert "&lt;script&gt;" in out
    assert "▲ +1.50%" in out and "#d62728" in out  # 상승: 빨강
    assert "▼ -1.10%" in out and "#1f77b4" in out  # 하락: 파랑
    assert "─ +0.00%" in out  # 보합
    assert "+1.20" in out  # 등락폭


def test_group_table_handles_missing_quotes():
    out = group_table_html("금리", [{"label": "미 10년물", "value": None, "kind": "pct", "change": None, "change_pct": None}])
    assert "데이터 없음" in out
