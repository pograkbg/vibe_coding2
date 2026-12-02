"""핵심 가설 스크리닝: 200일선 위 + 거래량 마름 (나머지 지표는 설명용).

- 조건(걸러내기): 종가 > 200일선, 거래량 < 20일 평균의 70%
- 설명용(조건 아님): RSI(14), 볼린저 위치(%B), MACD 상태 → 현재 상태만 보여 줌
- 근거 표시: 검증 구간 60일 t값, 승률을 함께 표시 (기준은 mix_simulation의 조합 ① 결과)
- 유니버스: S&P 500 ∪ 나스닥 100 (기준일 파일 기록)

실행: python scripts/screen_core.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import mix_simulation as ms  # noqa: E402

OUT = ROOT / "reports" / "screener_core.csv"
SIM = ROOT / "reports" / "mix_simulation.csv"
HYP = "종가>SMA200 + 거래량마름"


def describe(df: pd.DataFrame) -> dict:
    c = df["close"].astype(float)
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    pct_b = (c - (sma20 - 2 * std20)) / (4 * std20)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    return {
        "RSI(14)": round(float(rsi.iloc[-1]), 1),
        "볼린저 위치(%B)": round(float(pct_b.iloc[-1]) * 100, 1),
        "MACD 상태": "시그널선 위" if macd.iloc[-1] > sig.iloc[-1] else "시그널선 아래",
    }


def main() -> None:
    _, base_date = ms.universe_info()
    data = ms.load_all()
    sim = pd.read_csv(SIM, encoding="utf-8-sig")
    row = sim[sim["조합"] == HYP].iloc[0]
    evidence = (
        f"60일 검증 t {row['60일 검증 t']:.2f} · 승률 {row['60일 검증 승률(%)']:.1f}% · "
        f"초과수익 {row['60일 검증 초과(%)']:+.2f}%p (근거 약함, 통과 기준 미달)"
    )

    out = []
    for code, df in data.items():
        a = ms.atoms_for(df)
        last = a.iloc[-1]
        if not bool(last["valid"]):
            continue
        if bool(last["종가>SMA200"]) and bool(last["거래량마름"]):
            info = describe(df)
            out.append({
                "종목": code,
                "기준일": str(a.index[-1].date()),
                "종가": round(float(df["close"].iloc[-1]), 2),
                **info,
                "근거": evidence,
                "표시": "참고 후보 · 근거 약함",
            })

    res = pd.DataFrame(out).sort_values("종목").reset_index(drop=True)
    res.insert(0, "유니버스 기준일", base_date)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"유니버스 기준일 {base_date} · 종목 {len(data)}개 중 핵심 가설 해당 {len(res)}개")
    print(f"근거: {evidence}")
    print(res[["종목", "종가", "RSI(14)", "볼린저 위치(%B)", "MACD 상태"]].to_string(index=False))
    print(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
