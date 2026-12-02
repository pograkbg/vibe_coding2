"""유니버스 일봉 데이터를 미리 받아 캐시합니다 (data/cache). 이후 시뮬레이션은 캐시만 읽습니다.

실행: python scripts/fetch_universe.py [목록CSV 경로]   (기본: data/universe_sp500.csv)
"""

from __future__ import annotations

import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.collectors import fetch_ohlcv  # noqa: E402
from src.config import Ticker  # noqa: E402

START = date(2020, 12, 1)
END = date(2026, 12, 3)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "universe_sp500.csv"
    uni = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    tickers = uni["ticker"].dropna().unique().tolist()
    ok, fail = 0, []
    for i, code in enumerate(tickers, 1):
        try:
            df = fetch_ohlcv(Ticker(ticker=code, market="US", name=code), START, END, use_cache=True)
            ok += 1 if len(df) > 300 else 0
            if len(df) <= 300:
                fail.append(code)
        except Exception as exc:
            fail.append(code)
            print(f"실패: {code} - {type(exc).__name__}: {str(exc)[:80]}", flush=True)
        if i % 25 == 0:
            print(f"진행 {i}/{len(tickers)} (성공 {ok})", flush=True)
        time.sleep(0.2)
    print(f"완료: 성공 {ok}/{len(tickers)}, 실패 {len(fail)}개 {fail[:20]}", flush=True)


if __name__ == "__main__":
    main()
