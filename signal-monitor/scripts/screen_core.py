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
    r = float(rsi.iloc[-1])
    b = float(pct_b.iloc[-1]) * 100
    m_text, m_pts = macd_state(macd, sig)
    pts = rsi_points(r) + bollinger_points(b) + m_pts
    return {
        "RSI(14)": round(r, 1),
        "볼린저 위치(%B)": round(b, 1),
        "MACD": round(float(macd.iloc[-1]), 2),
        "시그널선": round(float(sig.iloc[-1]), 2),
        "MACD 상태": m_text,
        "점수": pts,
        "의견": opinion(pts),
    }


def rsi_points(r: float) -> int:
    """과매도(30 이하)일수록 매수 쪽 점수, 과열(70 이상)은 감점."""
    if r <= 30:
        return 2
    if r <= 40:
        return 1
    if r >= 70:
        return -2
    return 0


def bollinger_points(b: float) -> int:
    """%B(0=하단, 100=상단): 하단 근처면 가점, 상단 근처면 감점."""
    if b <= 20:
        return 2
    if b <= 40:
        return 1
    if b >= 80:
        return -1
    return 0


def opinion(points: int) -> str:
    if points >= 4:
        return "Strong buy"
    if points >= 2:
        return "Buy"
    return "Hold"


def macd_state(macd: pd.Series, sig: pd.Series) -> tuple[str, int]:
    """MACD 상태 문장과 점수. 상향 돌파 +2, 위+상승 +1, 아래+회복 +1, 위+약화 0, 아래+하락 -1, 하향 돌파 -2."""
    hist = macd - sig
    m, s = float(macd.iloc[-1]), float(sig.iloc[-1])
    pm, ps = float(macd.iloc[-2]), float(sig.iloc[-2])
    h_now, h_prev = float(hist.iloc[-1]), float(hist.iloc[-2])
    zero = "0선 위" if m > 0 else "0선 아래"
    if pm <= ps and m > s:
        return f"시그널선 상향 돌파 (오늘) · {zero}", 2
    if pm >= ps and m < s:
        return f"시그널선 하향 돌파 (오늘) · {zero}", -2
    if m > s:
        if h_now > h_prev:
            return f"시그널선 위 · 상승 중 · {zero}", 1
        return f"시그널선 위 · 위에서 약화 중 · {zero}", 0
    if h_now > h_prev:
        return f"시그널선 아래 · 아래에서 회복 중 · {zero}", 1
    return f"시그널선 아래 · 하락 중 · {zero}", -1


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
            })

    res = pd.DataFrame(out).sort_values(["점수", "종목"], ascending=[False, True]).reset_index(drop=True)
    res.insert(0, "유니버스 기준일", base_date)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"유니버스 기준일 {base_date} · 종목 {len(data)}개 중 핵심 가설 해당 {len(res)}개")
    print(f"근거: {evidence}")
    print(res[["종목", "종가", "RSI(14)", "볼린저 위치(%B)", "MACD 상태"]].to_string(index=False))
    print(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
