from datetime import datetime

import pandas as pd
import pytest

from src.collectors.base import DataError, cached_fetch, normalize_ohlcv
from src.config import Ticker, load_signal_settings
from src.pipeline import analyze_ticker
from src.signals.base import REGISTRY
from src.timeutil import KST
from tests.helpers import flat_frame, make_ohlcv


# ---------- collectors/base ----------

def test_cached_fetch_retries_then_succeeds(tmp_path):
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("temporary")
        return make_ohlcv(80)

    sleeps = []
    df = cached_fetch("T_TEST", flaky, cache_dir=tmp_path, sleep=sleeps.append)
    assert calls["n"] == 3
    assert len(sleeps) == 2
    assert len(df) == 80


def test_cached_fetch_uses_cache_on_second_call(tmp_path):
    calls = {"n": 0}

    def fetch():
        calls["n"] += 1
        return make_ohlcv(80)

    cached_fetch("T_CACHE", fetch, cache_dir=tmp_path)
    cached_fetch("T_CACHE", fetch, cache_dir=tmp_path)
    assert calls["n"] == 1


def test_cached_fetch_raises_data_error_after_retries(tmp_path):
    def empty():
        return pd.DataFrame()

    with pytest.raises(DataError):
        cached_fetch("T_EMPTY", empty, cache_dir=tmp_path, retries=2, sleep=lambda _: None)


def test_normalize_lowercases_and_handles_multiindex_and_tz():
    raw = make_ohlcv(10).rename(columns=str.capitalize)
    raw.index = raw.index.tz_localize("UTC")
    raw.columns = pd.MultiIndex.from_tuples([(c, "AAPL") for c in raw.columns])
    out = normalize_ohlcv(raw)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.tz is None


def test_normalize_drops_nonpositive_and_missing_close():
    df = make_ohlcv(10)
    df.iloc[2, df.columns.get_loc("close")] = float("nan")
    df.iloc[3, df.columns.get_loc("close")] = 0
    assert len(normalize_ohlcv(df)) == 8


# ---------- pipeline ----------

@pytest.fixture
def settings(tmp_path):
    return load_signal_settings(tmp_path / "none.json", REGISTRY)


def test_analyze_ticker_returns_snapshot_and_stats(settings):
    t = Ticker(ticker="AAPL", market="US", name="Apple", target_price=None)
    df = make_ohlcv(300, seed=5)
    res = analyze_ticker(t, df, settings, window=1, now=datetime(2030, 1, 1, 7, 30, tzinfo=KST))
    assert res.currency == "USD"
    assert res.as_of == df.index[-1].date()
    assert res.snapshot["matched_count"] >= 0
    assert res.snapshot["family_count"] <= res.snapshot["matched_count"]
    # 미보유 종목은 held_only 기본값에 따라 매도 시그널을 계산하지 않음 (PRD v2 §5.2)
    buy_ids = {sid for sid, cls in REGISTRY.items() if cls.direction == "buy"}
    assert set(res.stats["signal_id"]) == buy_ids
    assert res.stale is True  # 2030년 기준이면 데이터가 지연된 것으로 판정


def test_analyze_ticker_kr_currency_and_target_hit(settings):
    t = Ticker(ticker="005930", market="KR", name="삼성전자", target_price=1000.0)
    df = flat_frame(100, price=900.0)
    res = analyze_ticker(t, df, settings, window=1)
    assert res.currency == "KRW"
    assert any(m["id"] == "TARGET_PRICE_HIT" for m in res.snapshot["matched"])


def test_too_short_data_raises(settings):
    t = Ticker(ticker="AAPL", market="US", name="Apple")
    with pytest.raises(DataError):
        analyze_ticker(t, make_ohlcv(30), settings)


def test_per_ticker_override_is_applied(settings):
    df = make_ohlcv(300, seed=9)
    tuned = Ticker(ticker="AAPL", market="US", name="Apple", overrides={"RSI_REBOUND": {"threshold": 99}})
    res = analyze_ticker(tuned, df, settings).signal_results["RSI_REBOUND"]
    expected = REGISTRY["RSI_REBOUND"]({"threshold": 99}).compute(df)
    pd.testing.assert_frame_equal(res, expected)
