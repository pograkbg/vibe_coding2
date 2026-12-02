"""애널리스트 데이터를 매일 저장합니다 (나중에 예측력 검증용).

Yahoo는 과거 시점별 목표가 이력을 주지 않으므로, 실행한 날짜의 스냅샷을 쌓아 두어야 검증할 수 있습니다.

- 저장 위치: data/analyst_snapshots.csv (git 제외, data/cache 아래와 같은 방식)
- 같은 날짜·종목은 한 번만 저장합니다 (다시 실행해도 중복되지 않음).
- 대상: 미국 종목만 (config/watchlist.json의 미국 활성 종목 + 미국 유니버스). 국내는 검증에서 제외했습니다.

실행:  python scripts/snapshot_analyst.py
매일 한 번 실행하면 됩니다. 자동화는 4차(GitHub Actions)에서 함께 설정합니다.
"""

from __future__ import annotations

import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.analyst import fetch_analyst_raw, normalize_analyst, yahoo_symbol  # noqa: E402
from src.config import load_watchlist  # noqa: E402
from src.market_overview import fetch_quote  # noqa: E402
from walkforward_composite import US_UNIVERSE  # noqa: E402

OUT = ROOT / "data" / "analyst_snapshots.csv"
COLUMNS = [
    "date", "market", "ticker", "name", "price", "strong_buy", "buy", "hold", "sell", "strong_sell",
    "total", "target_mean", "target_high", "target_low", "upside_pct",
]


def targets(today: date) -> list[tuple[str, str, str]]:
    """(시장, 종목코드, 이름) 목록: 미국 관심종목 + 미국 유니버스 (국내 제외)."""
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str, str]] = []
    for t in load_watchlist(ROOT / "config" / "watchlist.json"):
        key = (t.market, t.ticker)
        if t.market == "US" and key not in seen:
            seen.add(key)
            out.append((t.market, t.ticker, t.name))
    for code in US_UNIVERSE:
        key = ("US", code)
        if key not in seen:
            seen.add(key)
            out.append(("US", code, code))
    return out


def snapshot(today: date) -> list[dict]:
    rows = []
    for market, code, name in targets(today):
        symbol = yahoo_symbol(market, code)
        raw = fetch_analyst_raw(symbol)
        q = fetch_quote(symbol)
        price = q["price"] if q else None
        norm = normalize_analyst(raw.get("targets"), raw.get("recs"), price)
        if norm is None:
            print(f"데이터 없음: {market} {code}", flush=True)
            continue
        c = norm["counts"] or {}
        rows.append(
            {
                "date": today.isoformat(),
                "market": market,
                "ticker": code,
                "name": name,
                "price": price,
                "strong_buy": c.get("strongBuy"),
                "buy": c.get("buy"),
                "hold": c.get("hold"),
                "sell": c.get("sell"),
                "strong_sell": c.get("strongSell"),
                "total": norm["total"],
                "target_mean": norm["target_mean"],
                "target_high": norm["target_high"],
                "target_low": norm["target_low"],
                "upside_pct": norm["upside_pct"],
            }
        )
        time.sleep(0.3)  # 호출 간격 (Yahoo 제한 회피)
    return rows


def main() -> None:
    today = date.today()
    new = pd.DataFrame(snapshot(today), columns=COLUMNS)
    if OUT.exists():
        old = pd.read_csv(OUT, dtype={"ticker": str})
        combined = pd.concat([old, new], ignore_index=True)
    else:
        combined = new
    combined = combined.drop_duplicates(subset=["date", "market", "ticker"], keep="last")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{today.isoformat()} 스냅샷 {len(new)}건 저장 (누적 {len(combined)}건): {OUT}")


if __name__ == "__main__":
    main()
