"""미국 종목 한글·영문·티커 검색 테스트 (샘플 목록 사용, 네트워크 불필요)."""

from src.stock_search import parse_us_listings, search_us

NASDAQ = (
    "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\n"
    "NVDA|NVIDIA Corporation - Common Stock|Q|N|N|100|N|N\n"
    "TEST|Test Co - Common Stock|Q|Y|N|100|N|N\n"
    "QQQ|Invesco QQQ Trust, Series 1|Q|N|N|100|Y|N\n"
    "File Creation Time: 1202202612:00|||||||\n"
)
OTHER = (
    "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\n"
    "BRK.B|Berkshire Hathaway Inc. New|N|BRK.B|N|100|N|BRK.B\n"
    "SPY|SPDR S&P 500 ETF Trust|P|SPY|Y|100|N|SPY\n"
)
LISTING = parse_us_listings(NASDAQ, OTHER)


def test_listing_maps_exchange_etf_and_dot_symbols():
    by_code = {r["code"]: r for _, r in LISTING.iterrows()}
    assert by_code["NVDA"]["market"] == "NASDAQ"
    assert by_code["SPY"]["market"] == "NYSE Arca" and by_code["SPY"]["etf"] == "ETF"
    assert "BRK-B" in by_code  # 점 표기는 Yahoo 표기로 변환
    assert "TEST" not in by_code  # 테스트 종목 제외
    assert "File Creation Time" not in " ".join(LISTING["name"])


def test_korean_alias_finds_nvidia_with_english_name():
    hits = search_us("엔비디아", LISTING)
    assert hits[0]["code"] == "NVDA"
    assert "엔비디아" in hits[0]["name"] and "NVIDIA" in hits[0]["name"]


def test_partial_korean_alias_works():
    assert search_us("엔비", LISTING)[0]["code"] == "NVDA"


def test_english_name_and_ticker_search():
    assert search_us("nvidia", LISTING)[0]["code"] == "NVDA"
    assert search_us("nvda", LISTING)[0]["code"] == "NVDA"


def test_dot_ticker_is_normalized_for_search():
    assert search_us("BRK.B", LISTING)[0]["code"] == "BRK-B"


def test_empty_query_returns_nothing():
    assert search_us("   ", LISTING) == []
