"""지수 구성 종목 갱신 파서와 검사 로직 테스트 (네트워크 불필요)."""

import pytest

from scripts.refresh_universe import check, parse_ndx100

SAMPLE_WIKITEXT = """{| class="wikitable sortable" id="constituents"
|-
! Ticker !! Company !! [[ISIN]] !! ICB
|-
| ADBE || [[Adobe Inc.]] || {{ISIN|sl=n|US00724F1012}} || Technology
|-
| BRK.B || [[Berkshire Hathaway]] || {{ISIN|sl=n|US0846707026}} || Financials
|-
| ADBE || [[Adobe Inc.]] (dup) || {{ISIN|sl=n|US00724F1012}} || Technology
|}
"""


def test_ndx_parser_keeps_tickers_names_and_removes_isin_templates():
    df = parse_ndx100(SAMPLE_WIKITEXT)
    assert list(df["ticker"]) == ["ADBE", "BRK-B"]  # 중복 제거, 점 표기는 하이픈으로
    assert df.iloc[0]["name"] == "Adobe Inc."
    assert "ISIN" not in " ".join(df["name"])


def test_check_accepts_expected_size_and_rejects_wrong_page():
    import pandas as pd

    check(pd.DataFrame({"ticker": [str(i) for i in range(101)]}), 101, "나스닥 100")
    with pytest.raises(ValueError):
        check(pd.DataFrame({"ticker": ["A", "B"]}), 101, "나스닥 100")
