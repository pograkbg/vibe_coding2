import json
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from src.config import ConfigError, load_signal_settings, load_watchlist
from src.signals.base import REGISTRY
from src.timeutil import KST, expected_as_of, is_stale


# ---------- config ----------

def _write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return path


def test_missing_watchlist_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_watchlist(tmp_path / "nope.json")


def test_invalid_entries_are_skipped_and_defaults_applied(tmp_path):
    p = _write(
        tmp_path / "w.json",
        {
            "tickers": [
                {"ticker": "aapl", "market": "us"},  # 대소문자 정규화, name 기본값
                {"ticker": "XXX", "market": "JP"},  # 잘못된 market
                {"ticker": "12345", "market": "KR"},  # 국내 코드 형식 오류
                {"ticker": "005930", "market": "KR", "target_price": "abc"},  # 잘못된 목표가 -> None
                {"ticker": "069500", "market": "KR", "enabled": False},  # 비활성
                {"market": "US"},  # ticker 누락
                "not-a-dict",
            ]
        },
    )
    tickers = load_watchlist(p)
    assert [(t.market, t.ticker) for t in tickers] == [("US", "AAPL"), ("KR", "005930")]
    assert tickers[0].name == "AAPL"
    assert tickers[0].asset_type == "stock"
    assert tickers[1].target_price is None


def test_duplicate_tickers_keep_first(tmp_path):
    p = _write(tmp_path / "w.json", {"tickers": [{"ticker": "AAPL", "market": "US"}, {"ticker": "AAPL", "market": "US", "name": "dup"}]})
    tickers = load_watchlist(p)
    assert len(tickers) == 1 and tickers[0].name == "AAPL"


def test_signal_settings_default_when_file_missing(tmp_path):
    settings = load_signal_settings(tmp_path / "missing.json", REGISTRY)
    assert set(settings) == set(REGISTRY)
    assert all(s.enabled for s in settings.values())


def test_signal_settings_merge_user_params_and_reject_bad_family(tmp_path):
    p = _write(
        tmp_path / "s.json",
        {"signals": {"RSI_REBOUND": {"enabled": False, "family": "bogus", "params": {"threshold": 25}}, "NOPE": {}}},
    )
    settings = load_signal_settings(p, REGISTRY)
    rsi = settings["RSI_REBOUND"]
    assert rsi.enabled is False
    assert rsi.family == REGISTRY["RSI_REBOUND"].family  # 잘못된 family는 기본값
    assert rsi.params["threshold"] == 25
    assert rsi.params["period"] == 14  # 나머지 기본값 유지


# ---------- timeutil ----------

def _kst(y, m, d, hh=0, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=KST)


def test_kr_before_close_uses_previous_weekday():
    # 2026-11-24 화요일
    assert expected_as_of("KR", _kst(2026, 11, 24, 10, 0)) == date(2026, 11, 23)


def test_kr_after_close_uses_today():
    assert expected_as_of("KR", _kst(2026, 11, 24, 16, 0)) == date(2026, 11, 24)


def test_kr_on_weekend_uses_friday():
    # 2026-11-28 토요일
    assert expected_as_of("KR", _kst(2026, 11, 28, 16, 0)) == date(2026, 11, 27)


def test_us_morning_run_uses_previous_day_and_skips_weekend():
    assert expected_as_of("US", _kst(2026, 11, 24, 7, 30)) == date(2026, 11, 23)
    # 월요일 07:30 KST -> 일요일 기준 -> 금요일
    assert expected_as_of("US", _kst(2026, 11, 23, 7, 30)) == date(2026, 11, 20)


def test_unknown_market_raises():
    with pytest.raises(ValueError):
        expected_as_of("JP", _kst(2026, 11, 24, 7, 30))


def test_is_stale_uses_business_day_lag():
    expected = date(2026, 11, 24)
    assert not is_stale(date(2026, 11, 20), expected)  # 영업일 2일 차이
    assert is_stale(date(2026, 11, 18), expected)  # 영업일 4일 차이
    assert not is_stale(expected, expected)
