"""종목명·코드 검색 (관심종목 추가용).

- 국내: 한국거래소 KIND의 상장법인 목록을 받아 회사명과 종목코드로 찾습니다. 하루 한 번 받아 캐시합니다.
- 미국: 티커를 직접 입력받습니다 (이름 검색은 Yahoo 검색 제한으로 이번 범위에서 제외).
- 검색 함수는 순수 함수라 목록만 있으면 네트워크 없이 테스트할 수 있습니다.
"""

from __future__ import annotations

import io
import logging
import urllib.request

import pandas as pd

logger = logging.getLogger(__name__)

KIND_URL = "https://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13"


def parse_kind_table(raw: bytes) -> pd.DataFrame:
    """KIND 다운로드 파일(EUC-KR/CP949 HTML 표)을 회사명·시장·종목코드 표로 바꿉니다."""
    text = raw.decode("cp949", errors="replace")
    df = pd.read_html(io.StringIO(text))[0]
    out = pd.DataFrame(
        {
            "name": df.iloc[:, 0].astype(str).str.strip(),
            "market": df.iloc[:, 1].astype(str).str.strip(),
            "code": df.iloc[:, 2].astype(str).str.strip().str.zfill(6),
        }
    )
    return out[out["code"].str.fullmatch(r"\d{6}")].reset_index(drop=True)


def fetch_kr_listing() -> pd.DataFrame:
    """KIND에서 상장법인 목록을 받습니다. 실패하면 빈 표."""
    try:
        req = urllib.request.Request(KIND_URL, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=60).read()
        return parse_kind_table(raw)
    except Exception as exc:
        logger.warning("국내 종목 목록 조회 실패: %s", exc)
        return pd.DataFrame(columns=["name", "market", "code"])


def search_kr(query: str, listing: pd.DataFrame, limit: int = 20) -> list[dict[str, str]]:
    """회사명(공백 무시, 대소문자 무시 부분 일치) 또는 6자리 코드로 찾습니다."""
    q = query.replace(" ", "").strip().lower()
    if not q or listing.empty:
        return []
    names = listing["name"].str.replace(" ", "", regex=False).str.lower()
    mask = names.str.contains(q, regex=False) | (listing["code"] == q)
    hits = listing[mask].head(limit)
    return [{"name": r["name"], "code": r["code"], "market": r["market"]} for _, r in hits.iterrows()]
