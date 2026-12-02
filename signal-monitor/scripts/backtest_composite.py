"""종합 점수 백테스트: 기술 · 시장 항목의 가중치별 사후 성과 (PRD v2 §5, 가중치 검증).

- 애널리스트 항목은 과거 시점별 데이터가 없어 제외합니다 (앞으로 저장해서 따로 검증).
- 점수는 봉 t의 종가와 t 이전 데이터만 사용합니다 (시그널 엔진은 룩어헤드 테스트 통과).
- 성과: 같은 날짜의 전체 종목 평균을 뺀 초과수익 (시장 전체 움직임 제거).
  · IC: 날짜별 점수와 미래 수익의 순위 상관(스피어만)의 평균. 0보다 클수록 점수가 방향을 맞춤.
  · 스프레드: 점수 상위 1/3 종목 − 하위 1/3 종목의 초과수익 평균 (%p).
- 기간: 앞 60%를 학습, 뒤 40%를 검증으로 나눠 학습 구간에서 좋아 보인 조합이 검증 구간에서도 유지되는지 봅니다.

실행:  python scripts/backtest_composite.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.collectors import fetch_ohlcv  # noqa: E402
from src.config import Ticker, load_signal_settings  # noqa: E402
from src.signals.base import REGISTRY  # noqa: E402
import src.signals  # noqa: E402,F401  (시그널 등록)

START = date(2020, 12, 1)
END = date(2026, 12, 3)
HORIZONS = (20, 60)
WARMUP = 200
UNIVERSE = [
    ("US", "SPY"), ("US", "QQQ"), ("US", "AAPL"), ("US", "MSFT"), ("US", "NVDA"), ("US", "AMZN"),
    ("US", "GOOGL"), ("US", "META"), ("US", "JPM"), ("US", "XOM"), ("US", "JNJ"), ("US", "KO"),
    ("KR", "005930"), ("KR", "000660"), ("KR", "035420"), ("KR", "005380"), ("KR", "051910"), ("KR", "069500"),
]
INDEX_OF = {"US": ("US", "SPY"), "KR": ("KR", "069500")}  # 국내 지수는 KODEX 200으로 대신합니다
REPORT = ROOT / "reports" / "backtest_composite.csv"

settings = load_signal_settings(ROOT / "config" / "none.json", REGISTRY)  # 기본값 사용
BUY = [s for s, c in REGISTRY.items() if c.direction == "buy" and s not in ("COMBO_RSI_MACD", "TARGET_PRICE_HIT")]
SELL = ["SELL_MA_BREAKDOWN", "SELL_MACD_BEAR_CROSS", "SELL_TRAILING_STOP"]  # 보유 정보 없이 계산 가능한 매도 시그널


def load(market: str, code: str) -> pd.DataFrame:
    return fetch_ohlcv(Ticker(ticker=code, market=market, name=code), START, END, use_cache=True)


def family_count(trig: dict[str, pd.Series], sids: list[str]) -> pd.Series:
    groups: dict[str, list[str]] = {}
    for s in sids:
        groups.setdefault(settings[s].family, []).append(s)
    total = None
    for members in groups.values():
        flag = pd.concat([trig[m] for m in members], axis=1).any(axis=1).astype(int)
        total = flag if total is None else total + flag
    return total


def ticker_frame(market: str, code: str, df: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].astype(float)
    trig = {s: REGISTRY[s]().compute(df, {})["triggered"].astype(bool) for s in BUY + SELL}
    buy_f = family_count(trig, BUY)
    sell_f = family_count(trig, SELL)

    sma20 = close.rolling(20).mean()
    sma60 = close.rolling(60).mean()
    r = pd.Series(np.nan, index=close.index)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    r = 100 - 100 / (1 + gain / loss)
    ma_pts = np.where(close > sma20, 15, -15)
    trend_pts = np.where(sma20 > sma60, 10, -10)
    rsi_pts = np.select([r > 70, r < 30], [-10, 10], 0)

    tech = np.clip(25 * (buy_f - sell_f) + ma_pts + trend_pts + rsi_pts, -100, 100)
    tech_buy = np.clip(25 * buy_f + ma_pts + trend_pts + rsi_pts, -100, 100)

    idx_close = index_df["close"].astype(float).reindex(close.index, method="ffill")
    idx_sma200 = index_df["close"].astype(float).rolling(200).mean().reindex(close.index, method="ffill")
    idx_ret20 = index_df["close"].astype(float).pct_change(20).reindex(close.index, method="ffill")
    mkt = np.clip(np.where(idx_close > idx_sma200, 60, -60) + np.where(idx_ret20 > 0, 40, -40), -100, 100)

    out = pd.DataFrame(
        {
            "date": close.index,
            "ticker": f"{market}:{code}",
            "tech": tech,
            "tech_buy": tech_buy,
            "mkt": mkt,
        },
        index=close.index,
    )
    for h in HORIZONS:
        out[f"fwd{h}"] = (close.shift(-h) / close - 1.0).values
    pos = np.arange(len(out))
    out = out[(pos >= WARMUP) & sma60.notna().values & r.notna().values]
    return out.dropna(subset=["tech", "mkt"])


def build_dataset() -> pd.DataFrame:
    frames = []
    index_cache: dict[str, pd.DataFrame] = {}
    for market, code in UNIVERSE:
        try:
            df = load(market, code)
            if market not in index_cache:
                im, icode = INDEX_OF[market]
                index_cache[market] = load(im, icode)
            frames.append(ticker_frame(market, code, df, index_cache[market]))
            print(f"로드 완료: {market} {code} ({len(df)}봉)", flush=True)
        except Exception as exc:  # 종목 단위 격리
            print(f"건너뜀: {market} {code} - {type(exc).__name__}: {exc}", flush=True)
    data = pd.concat(frames, ignore_index=True)
    data["date"] = pd.to_datetime(data["date"])
    for h in HORIZONS:
        col = f"fwd{h}"
        data[f"{col}_dm"] = data.groupby("date")[col].transform(lambda x: x - x.mean())
    counts = data.groupby("date")["ticker"].transform("count")
    return data[counts >= 5].reset_index(drop=True)


def evaluate(d: pd.DataFrame, score: pd.Series, h: int) -> tuple[float, float, int]:
    col = f"fwd{h}_dm"
    tmp = pd.DataFrame({"date": d["date"], "score": score, "y": d[col]}).dropna()
    if tmp.empty:
        return float("nan"), float("nan"), 0
    ic = tmp.groupby("date").apply(lambda g: g["score"].rank().corr(g["y"].rank()), include_groups=False).mean()
    pct = tmp.groupby("date")["score"].rank(pct=True)
    top = tmp.loc[pct >= 2 / 3, "y"].mean()
    bottom = tmp.loc[pct <= 1 / 3, "y"].mean()
    return float(ic), float((top - bottom) * 100), int(tmp["date"].nunique())


def main() -> None:
    data = build_dataset()
    dates = np.sort(data["date"].unique())
    cut = dates[int(len(dates) * 0.6)]
    print(f"\n표본: {data['ticker'].nunique()}개 종목, {len(dates)}개 날짜, 학습 ~ {pd.Timestamp(cut).date()}\n")

    variants = []
    for tech_share in (0.0, 0.5, 0.6, 50 / 70, 0.8, 1.0):
        label = f"기술 {tech_share:.0%} / 시장 {1 - tech_share:.0%}"
        variants.append((label, tech_share, "tech"))
    variants.append(("(참고) 매수만 기술 50 / 시장 50", 0.5, "tech_buy"))

    rows = []
    for label, wt, kind in variants:
        base = data["tech_buy"] if kind == "tech_buy" else data["tech"]
        score = wt * base + (1 - wt) * data["mkt"]
        for h in HORIZONS:
            for period, mask in (("학습", data["date"] <= cut), ("검증", data["date"] > cut)):
                ic, spread, n = evaluate(data[mask], score[mask], h)
                rows.append({"조합": label, "보유일": h, "구간": period, "IC": round(ic, 4), "상하위 스프레드(%p)": round(spread, 2), "날짜수": n})

    result = pd.DataFrame(rows)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(REPORT, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(result.to_string(index=False))
    print(f"\n저장: {REPORT}")


if __name__ == "__main__":
    main()
