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


NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
EXCHANGE_NAME = {"N": "NYSE", "A": "NYSE American", "P": "NYSE Arca", "Z": "Cboe BZX", "V": "IEX"}

# 한글 이름 -> 티커 (자주 찾는 미국 종목·ETF). 목록에 없는 이름은 여기에 추가합니다.
KR_ALIAS_US: dict[str, str] = {
    "엔비디아": "NVDA", "애플": "AAPL", "테슬라": "TSLA", "마이크로소프트": "MSFT", "알파벳": "GOOGL",
    "구글": "GOOGL", "아마존": "AMZN", "메타": "META", "페이스북": "META", "브로드컴": "AVGO",
    "넷플릭스": "NFLX", "에이엠디": "AMD", "인텔": "INTC", "마이크론": "MU", "퀄컴": "QCOM",
    "티에스엠씨": "TSM", "대만반도체": "TSM", "팔란티어": "PLTR", "오라클": "ORCL", "쿠팡": "CPNG",
    "코카콜라": "KO", "펩시": "PEP", "스타벅스": "SBUX", "나이키": "NKE", "디즈니": "DIS",
    "보잉": "BA", "엑슨모빌": "XOM", "존슨앤존슨": "JNJ", "비자": "V", "마스터카드": "MA",
    "버크셔해서웨이": "BRK-B", "제이피모건": "JPM", "월마트": "WMT", "맥도날드": "MCD",
    "코인베이스": "COIN", "마이크로스트래티지": "MSTR", "리비안": "RIVN", "포드": "F", "제너럴모터스": "GM",
    "유나이티드헬스": "UNH", "일라이릴리": "LLY", "노보노디스크": "NVO", "샵파이": "SHOP",
    "스파이": "SPY", "에스앤피500": "SPY", "큐큐큐": "QQQ", "나스닥100": "QQQ", "반도체ETF": "SMH",
    "아크": "ARKK", "티맥스": "TMUS", "시스코": "CSCO", "어도비": "ADBE", "세일즈포스": "CRM",
}


def _us_rows(text: str, symbol_col: int, name_col: int, etf_col: int, test_col: int, exchange_col: int | None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) <= max(symbol_col, name_col, etf_col, test_col) or line.startswith("File Creation"):
            continue
        if parts[test_col].strip() == "Y":
            continue  # 테스트 종목 제외
        symbol = parts[symbol_col].strip()
        if not symbol:
            continue
        exchange = "NASDAQ" if exchange_col is None else EXCHANGE_NAME.get(parts[exchange_col].strip(), "기타")
        rows.append(
            {
                "name": parts[name_col].strip(),
                "code": symbol.replace(".", "-"),  # Yahoo 표기 (BRK.B -> BRK-B)
                "market": exchange,
                "etf": "ETF" if parts[etf_col].strip() == "Y" else "",
            }
        )
    return rows


def parse_us_listings(nasdaq_text: str, other_text: str) -> pd.DataFrame:
    """NASDAQ 목록과 기타 거래소 목록을 합쳐 이름·티커·거래소 표로 만듭니다."""
    rows = _us_rows(nasdaq_text, symbol_col=0, name_col=1, etf_col=6, test_col=3, exchange_col=None)
    rows += _us_rows(other_text, symbol_col=0, name_col=1, etf_col=4, test_col=6, exchange_col=2)
    return pd.DataFrame(rows, columns=["name", "code", "market", "etf"]).drop_duplicates("code").reset_index(drop=True)


def fetch_us_listing() -> pd.DataFrame:
    """NASDAQ Trader에서 미국 상장 목록을 받습니다. 실패하면 빈 표."""
    try:
        def get(url: str) -> str:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return urllib.request.urlopen(req, timeout=60).read().decode("utf-8", errors="replace")

        return parse_us_listings(get(NASDAQ_LISTED_URL), get(OTHER_LISTED_URL))
    except Exception as exc:
        logger.warning("미국 종목 목록 조회 실패: %s", exc)
        return pd.DataFrame(columns=["name", "code", "market", "etf"])


def search_us(query: str, listing: pd.DataFrame, limit: int = 20) -> list[dict[str, str]]:
    """한글 이름(별칭 표), 영문 회사명, 티커로 찾습니다. 별칭으로 찾은 종목을 먼저 보여 줍니다."""
    q = query.replace(" ", "").strip()
    if not q:
        return []
    results: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(code: str, name: str | None = None, market: str | None = None, etf: str = "") -> None:
        if code in seen:
            return
        seen.add(code)
        if listing is not None and not listing.empty:
            row = listing[listing["code"] == code]
            if not row.empty:
                name = name or row.iloc[0]["name"]
                market = market or row.iloc[0]["market"]
                etf = etf or row.iloc[0]["etf"]
        results.append({"name": name or code, "code": code, "market": market or "US", "etf": etf})

    # 1) 한글 별칭 (부분 일치 허용: "엔비" -> 엔비디아). 표시는 "한글명 / 영문 정식명"
    for alias, code in KR_ALIAS_US.items():
        if q in alias or alias in q:
            en = None
            if listing is not None and not listing.empty:
                row = listing[listing["code"] == code]
                en = row.iloc[0]["name"] if not row.empty else None
            add(code, name=f"{alias} / {en}" if en else alias)
    # 2) 영문 회사명 또는 티커 (대소문자 무시, 부분 일치). BRK.B 같은 점 표기는 BRK-B로 맞춥니다
    if listing is not None and not listing.empty:
        upper = q.upper().replace(".", "-")
        by_symbol = listing[listing["code"] == upper]
        for _, r in by_symbol.iterrows():
            add(r["code"], r["name"], r["market"], r["etf"])
        by_name = listing[listing["name"].str.replace(" ", "", regex=False).str.lower().str.contains(q.lower(), regex=False)]
        for _, r in by_name.iterrows():
            if len(results) >= limit:
                break
            add(r["code"], r["name"], r["market"], r["etf"])
    return results[:limit]


def search_kr(query: str, listing: pd.DataFrame, limit: int = 20) -> list[dict[str, str]]:
    """회사명(공백 무시, 대소문자 무시 부분 일치) 또는 6자리 코드로 찾습니다."""
    q = query.replace(" ", "").strip().lower()
    if not q or listing.empty:
        return []
    names = listing["name"].str.replace(" ", "", regex=False).str.lower()
    mask = names.str.contains(q, regex=False) | (listing["code"] == q)
    hits = listing[mask].head(limit)
    return [{"name": r["name"], "code": r["code"], "market": r["market"]} for _, r in hits.iterrows()]
