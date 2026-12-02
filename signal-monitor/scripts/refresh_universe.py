"""지수 구성 종목 갱신 (S&P 500, 나스닥 100). 분기 1회 실행을 권장합니다.

- 결과: data/universe/<지수>_<YYYYMMDD>.csv (기준일이 파일 이름에 남음, 덮어쓰지 않음)
- 최신 기준: data/universe/current.json  (화면과 실험이 이 파일을 읽어 기준일을 표시·기록)
- 과거 파일은 지우지 않습니다. 실험 결과에 쓴 목록을 나중에 다시 확인할 수 있어야 합니다.
- 새로고침 버튼과는 별개입니다. 이 스크립트는 목록만 갱신하고 시세는 건드리지 않습니다.

실행: python scripts/refresh_universe.py
"""

from __future__ import annotations

import io
import json
import re
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UNI_DIR = ROOT / "data" / "universe"
CURRENT = UNI_DIR / "current.json"
UA = {"User-Agent": "Mozilla/5.0"}


def _wiki_raw(title: str) -> str:
    url = f"https://en.wikipedia.org/w/index.php?title={title}&action=raw"
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read().decode("utf-8")


def _wiki_html(title: str) -> str:
    url = f"https://en.wikipedia.org/wiki/{title}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read().decode("utf-8")


def parse_sp500(html: str) -> pd.DataFrame:
    t = pd.read_html(io.StringIO(html))[0]
    return pd.DataFrame(
        {
            "ticker": t["Symbol"].astype(str).str.replace(".", "-", regex=False).str.strip(),
            "name": t["Security"].astype(str).str.strip(),
        }
    )


def parse_ndx100(wikitext: str) -> pd.DataFrame:
    """위키텍스트 표에서 티커와 회사명을 읽습니다 (ISIN 같은 템플릿은 제거)."""
    i = wikitext.find("{|")
    j = wikitext.find("\n|}", i)
    rows = []
    for line in wikitext[i:j].splitlines():
        if line.startswith("| ") and "||" in line and "[[" in line:
            cells = [c.strip() for c in line[2:].split("||")]
            name = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", cells[1])
            name = re.sub(r"\{\{[^}]*\}\}", "", name).strip()
            rows.append({"ticker": cells[0].replace(".", "-").strip(), "name": name})
    return pd.DataFrame(rows).drop_duplicates("ticker").reset_index(drop=True)


def check(df: pd.DataFrame, expected: int, label: str) -> None:
    """목록 크기가 크게 어긋나면 저장하지 않습니다 (잘못된 페이지를 받았을 때 보호)."""
    if not (expected * 0.95 <= len(df) <= expected * 1.05):
        raise ValueError(f"{label} 종목 수가 이상합니다: {len(df)}개 (기대 약 {expected}개)")


def main() -> None:
    today = date.today().strftime("%Y%m%d")
    UNI_DIR.mkdir(parents=True, exist_ok=True)

    sp = parse_sp500(_wiki_html("List_of_S%26P_500_companies"))
    check(sp, 503, "S&P 500")
    ndx = parse_ndx100(_wiki_raw("List_of_NASDAQ-100_companies"))
    check(ndx, 101, "나스닥 100")

    sp_path = UNI_DIR / f"sp500_{today}.csv"
    ndx_path = UNI_DIR / f"ndx100_{today}.csv"
    sp.to_csv(sp_path, index=False, encoding="utf-8-sig")
    ndx.to_csv(ndx_path, index=False, encoding="utf-8-sig")

    current = {
        "기준일": date.today().isoformat(),
        "sp500": sp_path.name,
        "ndx100": ndx_path.name,
        "sp500_종목수": len(sp),
        "ndx100_종목수": len(ndx),
    }
    CURRENT.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"갱신 완료: S&P 500 {len(sp)}개, 나스닥 100 {len(ndx)}개 (기준일 {current['기준일']})")
    print(f"저장: {sp_path}\n저장: {ndx_path}\n최신 기준: {CURRENT}")


if __name__ == "__main__":
    main()
