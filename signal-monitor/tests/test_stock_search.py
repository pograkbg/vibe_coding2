"""국내 종목 이름·코드 검색 테스트 (네트워크 불필요, 샘플 목록 사용)."""

import pandas as pd

from src.stock_search import parse_kind_table, search_kr

LISTING = pd.DataFrame(
    [
        {"name": "제주반도체", "market": "코스닥", "code": "080220"},
        {"name": "삼성전자", "market": "유가", "code": "005930"},
        {"name": "삼성전기", "market": "유가", "code": "009150"},
    ]
)


def test_search_by_partial_name_ignores_spaces_and_case():
    hits = search_kr("제주 반도", LISTING)
    assert [h["code"] for h in hits] == ["080220"]


def test_search_by_code():
    hits = search_kr("005930", LISTING)
    assert hits[0]["name"] == "삼성전자"


def test_search_returns_multiple_matches():
    hits = search_kr("삼성", LISTING)
    assert {h["code"] for h in hits} == {"005930", "009150"}


def test_empty_query_or_empty_listing_returns_nothing():
    assert search_kr("", LISTING) == []
    assert search_kr("삼성", pd.DataFrame(columns=["name", "market", "code"])) == []


def test_parse_kind_table_keeps_only_six_digit_codes():
    html_table = (
        "<table><tr><th>회사명</th><th>시장구분</th><th>종목코드</th></tr>"
        "<tr><td>제주반도체</td><td>코스닥</td><td>80220</td></tr>"
        "<tr><td>이상한회사</td><td>유가</td><td>ABC</td></tr></table>"
    )
    df = parse_kind_table(html_table.encode("cp949"))
    assert list(df["code"]) == ["080220"]  # 앞자리 0 복원, 숫자가 아닌 코드는 제외
    assert df.iloc[0]["name"] == "제주반도체"
