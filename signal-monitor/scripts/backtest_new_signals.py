"""새 기준 검증: 52주 고가 근접(NEAR_52W_HIGH)과 200일선 필터.

- 평가 단위: 발생 시점의 이후 수익을 같은 날짜 유니버스 평균으로 뺀 초과수익 (시장 흐름 제거).
- 변형:
  · 52주 고가 근접 (단독)
  · 52주 고가 근접 + 200일선 위 (결합)
  · 52주 고가 근접 + 200일선 아래 (필터가 빼 준 효과를 보기 위한 대조군)
  · 200일선 위 상태 전체 (필터 단독)
- 보고: 전체 기간, 2024년 이후(시간 외 검증), 연도별.
- 글로벌 충격 구간(코로나 폭락, 관세 충격)은 제외합니다.
- 통계: 월 평균 초과수익의 t값 (날짜가 겹치는 문제를 줄이기 위해 월 단위로 묶음).

실행: python scripts/backtest_new_signals.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import backtest_composite as bc  # noqa: E402
import walkforward_composite as wf  # noqa: E402
from src.signals.base import REGISTRY  # noqa: E402

OUT = ROOT / "reports" / "backtest_new_signals.csv"
HORIZONS = (20, 60)


def ticker_rows(code: str, df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].astype(float)
    near = REGISTRY["NEAR_52W_HIGH"]().compute(df, {})["triggered"].astype(bool)
    sma200 = close.rolling(200).mean()
    above = (close > sma200).fillna(False)
    out = pd.DataFrame(
        {
            "date": close.index,
            "ticker": code,
            "near": near.values,
            "above200": above.values,
            "ready": (sma200.notna() & (np.arange(len(close)) >= 252)),
        },
        index=close.index,
    )
    for h in HORIZONS:
        out[f"fwd{h}"] = (close.shift(-h) / close - 1.0).values
    return out[out["ready"]].drop(columns="ready")


def build() -> pd.DataFrame:
    frames = []
    for code in wf.US_UNIVERSE:
        try:
            df = bc.load("US", code)
            frames.append(ticker_rows(code, df))
        except Exception as exc:
            print(f"건너뜀: {code} - {type(exc).__name__}: {exc}", flush=True)
    data = pd.concat(frames, ignore_index=True)
    data["date"] = pd.to_datetime(data["date"])
    data = wf.drop_event_windows(data)
    for h in HORIZONS:
        data[f"fwd{h}_dm"] = data.groupby("date")[f"fwd{h}"].transform(lambda x: x - x.mean())
    counts = data.groupby("date")["ticker"].transform("count")
    return data[counts >= 10].reset_index(drop=True)


def summarize(rows: pd.DataFrame, h: int) -> dict:
    col = f"fwd{h}_dm"
    d = rows.dropna(subset=[col])
    if d.empty:
        return {"n": 0, "초과(%)": np.nan, "승률(%)": np.nan, "t값": np.nan, "날짜수": 0}
    monthly = d.groupby(d["date"].dt.to_period("M"))[col].mean()
    t = monthly.mean() / monthly.std() * np.sqrt(len(monthly)) if len(monthly) > 2 and monthly.std() > 0 else np.nan
    return {
        "n": int(len(d)),
        "초과(%)": round(d[col].mean() * 100, 2),
        "승률(%)": round((d[col] > 0).mean() * 100, 1),
        "t값": round(float(t), 2),
        "날짜수": int(d["date"].nunique()),
    }


def main() -> None:
    data = build()
    print(f"표본: {data['ticker'].nunique()}개 종목, {data['date'].nunique()}개 날짜 (글로벌 충격 구간 제외)\n", flush=True)

    variants = {
        "52주 고가 근접": data["near"],
        "52주 고가 근접 + 200일선 위": data["near"] & data["above200"],
        "52주 고가 근접 + 200일선 아래 (대조군)": data["near"] & ~data["above200"],
        "200일선 위 상태 (필터 단독)": data["above200"],
    }
    periods = {
        "전체": pd.Series(True, index=data.index),
        "2024~ (시간 외)": data["date"] >= "2024-01-01",
    }

    rows = []
    for pname, pmask in periods.items():
        for vname, vmask in variants.items():
            for h in HORIZONS:
                sub = data[pmask & vmask]
                rows.append({"구간": pname, "변형": vname, "보유일": h, **summarize(sub, h)})
    result = pd.DataFrame(rows)

    print("[성과: 같은 날짜 유니버스 평균 대비 초과수익]")
    pd.set_option("display.width", 200)
    print(result.to_string(index=False))

    print("\n[연도별 초과수익(%), 보유 60일]")
    yearly = []
    for year in sorted(data["date"].dt.year.unique()):
        ymask = data["date"].dt.year == year
        row = {"연도": year}
        for vname, vmask in variants.items():
            row[vname] = summarize(data[ymask & vmask], 60)["초과(%)"]
        yearly.append(row)
    print(pd.DataFrame(yearly).to_string(index=False))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
