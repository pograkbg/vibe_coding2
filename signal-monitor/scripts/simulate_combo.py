"""조합 시그널(RSI 과매도 후 MACD 상향돌파) 파라미터 시뮬레이션.

목적
- 표본 30건 이상을 확보할 수 있는 파라미터(lookback, RSI 기준)를 찾고
- 학습 기간에서 고른 설정이 검증 기간에서도 기준선을 이기는지 확인합니다.

방법
- 긴 기간(1990~현재) + 여러 종목을 합쳐서 표본을 늘립니다.
- 학습(SPLIT 이전)과 검증(SPLIT 이후)을 나누고, 각 구간을 따로 계산합니다(라벨이 구간을 넘지 않음).
- 종목별로 n, 승률, 기준선을 계산한 뒤, 종목을 합산(n 가중)해서 풀링 지표를 만듭니다.
- 승률의 95% 신뢰구간 반폭(±)을 함께 보여줍니다.

실행 (프로젝트 루트에서):
    python scripts/simulate_combo.py
결과: reports/combo_simulation.csv
"""

from __future__ import annotations

import itertools
import logging
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest_stats import stats_table  # noqa: E402
from src.collectors import fetch_ohlcv  # noqa: E402
from src.collectors.base import DataError  # noqa: E402
from src.config import REPORT_DIR, Ticker  # noqa: E402
from src.signals.combo import ComboRsiMacd  # noqa: E402

logging.basicConfig(level=logging.WARNING)

START = pd.Timestamp("1990-01-01").date()
END = pd.Timestamp.today().date() + pd.Timedelta(days=1)
SPLIT = pd.Timestamp("2015-01-01")
HORIZON = 20
MIN_N = 30

UNIVERSE = [
    ("US", "SPY"), ("US", "QQQ"), ("US", "AAPL"), ("US", "MSFT"), ("US", "JNJ"), ("US", "XOM"),
    ("KR", "005930"), ("KR", "000660"), ("KR", "005380"), ("KR", "035420"), ("KR", "051910"), ("KR", "069500"),
]
GRID = list(itertools.product([5, 10, 20], [30, 35, 40]))  # (lookback, RSI 기준)


def _period_slices(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "전체": df,
        "학습": df[df.index < SPLIT],
        "검증": df[df.index >= SPLIT],
    }


def _combo_row(df: pd.DataFrame, lookback: int, th: int) -> dict:
    out = ComboRsiMacd({"lookback": lookback, "rsi_threshold": th}).compute(df)
    row = stats_table(df, {"C": out}, horizons=(HORIZON,), min_sample=MIN_N).iloc[0]
    return {"n": int(row["n"]), "win": row["win_rate_pct"], "base": row["baseline_win_rate_pct"]}


def collect() -> pd.DataFrame:
    records = []
    for market, code in UNIVERSE:
        try:
            df = fetch_ohlcv(Ticker(ticker=code, market=market, name=code), START, END)
        except DataError as exc:
            print(f"[건너뜀] {market} {code}: {exc}")
            continue
        print(f"[수집] {market} {code}: {df.index[0].date()} ~ {df.index[-1].date()} ({len(df)}봉)")
        for period, sub in _period_slices(df).items():
            if len(sub) < 100:
                continue
            for lookback, th in GRID:
                r = _combo_row(sub, lookback, th)
                records.append({"ticker": code, "period": period, "lookback": lookback, "rsi_th": th, **r})
    return pd.DataFrame(records)


def pool(per_ticker: pd.DataFrame) -> pd.DataFrame:
    """종목별 결과를 n 가중으로 합산합니다."""
    rows = []
    d = per_ticker.dropna(subset=["win"])
    for (period, lb, th), g in d.groupby(["period", "lookback", "rsi_th"]):
        n = int(g["n"].sum())
        if n == 0:
            rows.append({"period": period, "lookback": lb, "rsi_th": th, "n": 0, "win": None, "base": None, "diff": None, "ci95": None, "종목수": 0})
            continue
        win = float((g["win"] * g["n"]).sum() / n)
        base = float((g["base"] * g["n"]).sum() / n)
        p = win / 100
        ci = 1.96 * math.sqrt(p * (1 - p) / n) * 100
        rows.append(
            {
                "period": period,
                "lookback": lb,
                "rsi_th": th,
                "n": n,
                "win": round(win, 1),
                "base": round(base, 1),
                "diff": round(win - base, 1),
                "ci95": round(ci, 1),
                "종목수": int((g["n"] > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    per_ticker = collect()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    per_ticker.to_csv(REPORT_DIR / "combo_simulation_per_ticker.csv", index=False, encoding="utf-8-sig")

    summary = pool(per_ticker)
    summary.to_csv(REPORT_DIR / "combo_simulation.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    for period in ["학습", "검증"]:
        s = summary[summary["period"] == period].sort_values(["lookback", "rsi_th"])
        print(f"\n== {period} 구간 (풀링, 20거래일) ==")
        print(s[["lookback", "rsi_th", "n", "win", "base", "diff", "ci95", "종목수"]].to_string(index=False))

    print("\n주의: 학습 구간에서 고른 설정을 검증 구간에서 확인하세요. 검증 구간 n이 30 미만이면 결론을 내리지 않습니다.")


if __name__ == "__main__":
    main()
