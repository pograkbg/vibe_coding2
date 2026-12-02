"""설정 로더, 프로파일, 주봉 변환, 보유 필드 검증 (PRD v2 §5, FR-1)."""

import json
from datetime import datetime

import pandas as pd
import pytest

from src.config import ConfigError, parse_ticker
from src.pipeline import to_weekly
from src.settings_loader import DEFAULT_PROFILES, get_profile, load_profiles, load_settings


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_missing_settings_file_uses_defaults(tmp_path):
    s = load_settings(tmp_path / "none.json")
    assert s.markets == ("US", "KR")
    assert s.horizon_profile == "short"
    assert s.sell_scope == "held_only"
    assert s.round_trip_cost_pct == pytest.approx(0.2)


def test_invalid_values_fall_back_to_defaults(tmp_path):
    p = _write(
        tmp_path / "s.json",
        {"markets": ["JP", "KR"], "horizon_profile": "yearly", "sell_scope": "sometimes", "round_trip_cost_pct": -1},
    )
    s = load_settings(p)
    assert s.markets == ("KR",)
    assert s.horizon_profile == "short"
    assert s.sell_scope == "held_only"
    assert s.round_trip_cost_pct == pytest.approx(0.2)


def test_all_invalid_markets_fall_back_to_both(tmp_path):
    p = _write(tmp_path / "s.json", {"markets": ["JP"]})
    assert load_settings(p).markets == ("US", "KR")


def test_settings_file_root_must_be_object(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("[1,2]", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(p)


def test_profiles_load_mid_as_weekly_with_longer_horizons(tmp_path):
    profiles = load_profiles(tmp_path / "none.json")
    assert profiles["short"].bar == "daily"
    assert profiles["mid"].bar == "weekly"
    assert profiles["mid"].horizons == (20, 60)
    assert profiles["mid"].window_days == 5


def test_unknown_profile_raises():
    with pytest.raises(ConfigError):
        get_profile("yearly", DEFAULT_PROFILES)


def test_invalid_profile_fields_keep_fallback(tmp_path):
    p = _write(tmp_path / "p.json", {"profiles": {"mid": {"bar": "monthly", "window_days": 9}}})
    mid = load_profiles(p)["mid"]
    assert mid.bar == DEFAULT_PROFILES["mid"].bar
    assert mid.window_days == DEFAULT_PROFILES["mid"].window_days


def test_to_weekly_drops_unfinished_current_week():
    idx = pd.bdate_range("2024-01-01", periods=15)  # 1/1(월)~1/19(금), 3주
    df = pd.DataFrame(
        {"open": 1.0, "high": 2.0, "low": 0.5, "close": range(1, 16), "volume": 10.0},
        index=idx,
        dtype=float,
    )
    wed = datetime(2024, 1, 17)  # 이번 주 금요일(1/19) 장 마감 전
    weekly = to_weekly(df, wed)
    assert weekly.index[-1].date().isoformat() == "2024-01-12"
    assert weekly["close"].iloc[-1] == 10.0  # 1/8~1/12 주의 마지막 종가


def test_to_weekly_keeps_current_week_after_friday():
    idx = pd.bdate_range("2024-01-01", periods=15)
    df = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.0, "volume": 10.0}, index=idx)
    weekly = to_weekly(df, datetime(2024, 1, 20))  # 토요일: 이번 주 확정
    assert weekly.index[-1].date().isoformat() == "2024-01-19"


def test_holding_fields_parse_and_invalid_values_are_ignored():
    t = parse_ticker(
        {
            "ticker": "AAPL",
            "market": "US",
            "held": True,
            "entry_price": 150,
            "entry_date": "2026-01-05",
            "take_profit_price": -1,
        }
    )
    assert t.held is True
    assert t.entry_price == 150.0
    assert t.entry_date == "2026-01-05"
    assert t.take_profit_price is None


def test_missing_holding_fields_default_to_not_held():
    t = parse_ticker({"ticker": "SPY", "market": "US"})
    assert t.held is False
    assert t.entry_price is None
    assert t.entry_date is None
