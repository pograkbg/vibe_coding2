import json

import pytest

from src.config import load_watchlist
from src.watchlist_store import add_ticker, list_tickers, make_ticker, save_edits


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_add_creates_file_and_normalizes(tmp_path):
    p = tmp_path / "w.json"
    add_ticker(p, make_ticker("us", "aapl", "Apple", None))
    data = _read(p)
    assert data["tickers"][0]["ticker"] == "AAPL"
    assert data["tickers"][0]["market"] == "US"
    assert load_watchlist(p)[0].name == "Apple"


def test_add_rejects_duplicate(tmp_path):
    p = tmp_path / "w.json"
    add_ticker(p, make_ticker("KR", "005930", "삼성전자"))
    with pytest.raises(ValueError):
        add_ticker(p, make_ticker("KR", "005930"))


def test_make_ticker_rejects_bad_kr_code_and_bad_market():
    with pytest.raises(ValueError):
        make_ticker("KR", "ABC")
    with pytest.raises(ValueError):
        make_ticker("JP", "7203")


def test_save_edits_removes_missing_rows_and_keeps_overrides(tmp_path):
    p = tmp_path / "w.json"
    p.write_text(
        json.dumps(
            {
                "tickers": [
                    {"ticker": "005930", "market": "KR", "name": "삼성전자", "overrides": {"RSI_REBOUND": {"threshold": 25}}, "target_price": 70000},
                    {"ticker": "AAPL", "market": "US", "name": "Apple"},
                ]
            }
        ),
        encoding="utf-8",
    )
    save_edits(
        p,
        [{"market": "KR", "ticker": "005930", "name": "삼성", "target_price": 0, "enabled": False}],
    )
    data = _read(p)["tickers"]
    assert len(data) == 1
    assert data[0]["name"] == "삼성"
    assert data[0]["target_price"] is None
    assert data[0]["enabled"] is False
    assert data[0]["overrides"] == {"RSI_REBOUND": {"threshold": 25}}
    assert [t.ticker for t in list_tickers(p)] == ["005930"]
    assert load_watchlist(p) == []  # 비활성은 차트 대상에서 제외


def test_save_edits_treats_nan_target_as_none(tmp_path):
    p = tmp_path / "w.json"
    save_edits(p, [{"market": "US", "ticker": "SPY", "name": "", "target_price": float("nan"), "enabled": True}])
    item = _read(p)["tickers"][0]
    assert item["target_price"] is None
    assert item["name"] == "SPY"


def test_save_edits_rejects_invalid_rows_without_writing(tmp_path):
    p = tmp_path / "w.json"
    add_ticker(p, make_ticker("US", "AAPL"))
    before = p.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        save_edits(p, [{"market": "KR", "ticker": "XYZ", "name": "", "target_price": None, "enabled": True}])
    assert p.read_text(encoding="utf-8") == before
