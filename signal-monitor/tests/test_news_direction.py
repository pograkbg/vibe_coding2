"""방향 판정(상승·보합·하락)과 뉴스 정규화 테스트 (네트워크 불필요)."""

from datetime import datetime, timedelta, timezone

import pytest

from src.market_overview import direction
from src.news import format_ago, normalize_news

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


# --- 방향 판정 ---------------------------------------------------------------

@pytest.mark.parametrize(
    "change, expected",
    [(1.2, "up"), (-0.8, "down"), (0.03, "flat"), (-0.05, "flat"), (0.0, "flat"), (None, "none")],
)
def test_direction_thresholds(change, expected):
    assert direction(change) == expected


def test_direction_custom_threshold():
    assert direction(0.3, threshold=0.5) == "flat"


# --- 뉴스 정규화 -------------------------------------------------------------

def _new_style(title, url, publisher, pub_date):
    return {"id": title, "content": {"title": title, "pubDate": pub_date, "provider": {"displayName": publisher}, "canonicalUrl": {"url": url}}}


def _old_style(title, link, publisher, ts):
    return {"title": title, "link": link, "publisher": publisher, "providerPublishTime": ts}


def test_both_yfinance_shapes_are_normalized():
    items = [
        _new_style("새 형식 기사", "https://ex.com/a", "Reuters", "2026-12-02T10:00:00Z"),
        _old_style("옛 형식 기사", "https://ex.com/b", "Bloomberg", int(NOW.timestamp()) - 60),
    ]
    out = normalize_news(items)
    assert [r["title"] for r in out] == ["옛 형식 기사", "새 형식 기사"]  # 최신순
    assert out[0]["publisher"] == "Bloomberg"
    assert out[1]["url"] == "https://ex.com/a"


def test_duplicates_and_empty_titles_are_dropped():
    items = [
        _new_style("같은 제목", "https://ex.com/1", "A", "2026-12-02T09:00:00Z"),
        _new_style("같은 제목", "https://ex.com/2", "B", "2026-12-02T08:00:00Z"),
        {"content": {"title": ""}},
        "not a dict",
    ]
    out = normalize_news(items)
    assert len(out) == 1
    assert out[0]["publisher"] == "A"


def test_limit_applies_after_sorting():
    items = [_new_style(f"기사 {i}", f"https://ex.com/{i}", "P", f"2026-12-02T{i:02d}:00:00Z") for i in range(1, 6)]
    out = normalize_news(items, limit=2)
    assert [r["title"] for r in out] == ["기사 5", "기사 4"]


def test_missing_fields_fall_back_safely():
    out = normalize_news([{"title": "출처 없는 기사"}])
    assert out[0]["publisher"] == "출처 미상"
    assert out[0]["published"] is None
    assert out[0]["url"] is None


def test_format_ago_buckets():
    assert format_ago(NOW - timedelta(minutes=5), NOW) == "5분 전"
    assert format_ago(NOW - timedelta(hours=3), NOW) == "3시간 전"
    assert format_ago(NOW - timedelta(days=2), NOW) == "2일 전"
    assert format_ago(None, NOW) == "시간 미상"
