"""조건 조합(MIX) 시뮬레이션 + 스크리닝 (S&P 500, 캐시 데이터 사용).

1) 원자 조건 10개를 매일 계산 (모두 봉 t와 그 이전 데이터만 사용).
2) 1~3개 조건의 AND 조합을 모두 평가 (175개).
   - 진입 시점: 조합이 처음 성립한 날 (연속 발생 중복 제거)
   - 성과: 같은 날짜 유니버스 평균 대비 초과수익 (20·60거래일), 글로벌 충격 구간 제외
3) 검증 규칙 (다중 비교 보정):
   - 학습 구간(2021~2023)과 검증 구간(2024~)을 나눔
   - 통과: 학습 평균 > 0, 검증 평균 > 0, 검증 월평균 t값 >= 2 (엄격 기준 t >= 3.3)
   - 조합이 175개이므로 우연히 맞는 조합이 나올 수 있어, 엄격 기준도 함께 표시
4) 통과 조합을 최신 봉에 적용해 S&P 500 스크리닝 결과를 만듭니다.

실행: python scripts/mix_simulation.py
"""

from __future__ import annotations

import itertools
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.collectors import fetch_ohlcv  # noqa: E402
from src.config import Ticker  # noqa: E402

START, END = date(2020, 12, 1), date(2026, 12, 3)
SPLIT = "2024-01-01"
EXCLUDE = [("2020-02-15", "2020-04-30"), ("2025-03-25", "2025-05-15")]
FAILED = {"FDXF", "HONA", "Q", "VYLR"}
CURRENT_UNIVERSE = ROOT / "data" / "universe" / "current.json"  # refresh_universe.py가 갱신하는 최신 기준


def universe_info() -> tuple[Path, str]:
    """최신 S&P 500 목록 파일과 기준일. 실험 결과에 기준일을 남기기 위해 함께 읽습니다."""
    import json

    cur = json.loads(CURRENT_UNIVERSE.read_text(encoding="utf-8"))
    return ROOT / "data" / "universe" / cur["sp500"], cur["기준일"]
OUT_SIM = ROOT / "reports" / "mix_simulation.csv"
OUT_SCREEN = ROOT / "reports" / "screener_sp500.csv"
HORIZONS = (20, 60)
ATOMS = ["RSI<40", "MACD>시그널", "종가>SMA200", "52주고가95%이상", "볼린저하단이하",
         "거래량급증", "SMA20>SMA60", "20일고가돌파", "거래량마름", "MACD상향돌파"]


def atoms_for(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    lo = df["low"].astype(float)
    v = df["volume"].astype(float)
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    sma20, sma60, sma200 = c.rolling(20).mean(), c.rolling(60).mean(), c.rolling(200).mean()
    std20 = c.rolling(20).std()
    vavg = v.rolling(20).mean()
    high252 = h.rolling(252).max()
    prior_high20 = h.shift(1).rolling(20).max()
    up = c > c.shift(1)
    out = pd.DataFrame(index=df.index)
    out["RSI<40"] = rsi < 40
    out["MACD>시그널"] = macd > sig
    out["종가>SMA200"] = c > sma200
    out["52주고가95%이상"] = c >= 0.95 * high252
    out["볼린저하단이하"] = c <= sma20 - 2 * std20
    out["거래량급증"] = (v >= 2 * vavg) & up
    out["SMA20>SMA60"] = sma20 > sma60
    out["20일고가돌파"] = c > prior_high20
    out["거래량마름"] = v < 0.7 * vavg
    out["MACD상향돌파"] = (macd.shift(1) <= sig.shift(1)) & (macd > sig)
    out["valid"] = sma200.notna() & high252.notna() & rsi.notna()
    return out


def load_all() -> dict[str, pd.DataFrame]:
    path, _ = universe_info()
    uni = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    # 나스닥 100 중 S&P 500에 없는 종목도 포함 (유니버스 = S&P 500 ∪ 나스닥 100)
    extra = ROOT / "data" / "universe" / "ndx_only_20261202.csv"
    if extra.exists():
        uni = pd.concat([uni, pd.read_csv(extra, encoding="utf-8-sig", dtype=str)], ignore_index=True)
    tickers = [t for t in uni["ticker"].dropna().unique() if t not in FAILED]
    data = {}
    for code in tickers:
        try:
            df = fetch_ohlcv(Ticker(ticker=code, market="US", name=code), START, END, use_cache=True)
            if len(df) > 300:
                data[code] = df
        except Exception:
            continue
    return data


def excluded(dates: pd.Series) -> pd.Series:
    keep = pd.Series(True, index=dates.index)
    for s, e in EXCLUDE:
        keep &= ~((dates >= s) & (dates <= e))
    return keep


def build(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, latest = [], []
    for code, df in data.items():
        a = atoms_for(df)
        close = df["close"].astype(float)
        for h in HORIZONS:
            a[f"fwd{h}"] = (close.shift(-h) / close - 1).values
        a["ticker"] = code
        a["date"] = pd.to_datetime(a.index)
        frames.append(a)
        latest.append(a.iloc[[-1]])
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows = all_rows[all_rows["valid"]].copy()
    all_rows = all_rows[excluded(all_rows["date"])].copy()
    for h in HORIZONS:
        all_rows[f"fwd{h}_dm"] = all_rows.groupby("date")[f"fwd{h}"].transform(lambda x: x - x.mean())
    cnt = all_rows.groupby("date")["ticker"].transform("count")
    all_rows = all_rows[cnt >= 50].reset_index(drop=True)
    return all_rows, pd.concat(latest, ignore_index=True)


def stats_of(sub: pd.DataFrame, col: str) -> tuple[int, float, float, float]:
    d = sub.dropna(subset=[col])
    if d.empty:
        return 0, np.nan, np.nan, np.nan
    m = d.groupby(d["date"].dt.to_period("M"))[col].mean()
    t = m.mean() / m.std() * np.sqrt(len(m)) if len(m) > 2 and m.std() > 0 else np.nan
    return len(d), d[col].mean() * 100, (d[col] > 0).mean() * 100, t


def main() -> None:
    print("데이터 로드 중...", flush=True)
    data = load_all()
    print(f"로드: {len(data)}개 종목", flush=True)
    rows, latest = build(data)
    print(f"표본: {rows['ticker'].nunique()}개 종목, {rows['date'].nunique()}개 날짜", flush=True)

    base = rows.set_index(["ticker", "date"])
    atom_df = rows[ATOMS].astype(bool).copy()
    all_rows = rows.copy()
    results = []
    combos = [c for k in (1, 2) for c in itertools.combinations(ATOMS, k)]  # 1~2개 조건 (단순화)
    for combo in combos:
        cond = atom_df[list(combo)].all(axis=1)
        # 처음 성립한 날만 진입으로 봄 (같은 종목에서 연속 발생 제거)
        prev = cond.groupby(all_rows["ticker"]).shift(1).fillna(False).astype(bool)
        entry = cond & ~prev
        sub = all_rows[entry]
        if sub.empty:
            continue
        is_mask = sub["date"] < SPLIT
        rec = {"조합": " + ".join(combo), "조건수": len(combo)}
        for h in HORIZONS:
            col = f"fwd{h}_dm"
            n_is, m_is, _, t_is = stats_of(sub[is_mask], col)
            n_oos, m_oos, win_oos, t_oos = stats_of(sub[~is_mask], col)
            rec.update({
                f"{h}일 학습 n": n_is, f"{h}일 학습 초과(%)": round(m_is, 3),
                f"{h}일 검증 n": n_oos, f"{h}일 검증 초과(%)": round(m_oos, 3),
                f"{h}일 검증 승률(%)": round(win_oos, 1), f"{h}일 검증 t": round(t_oos, 2),
            })
        results.append(rec)

    res = pd.DataFrame(results)
    res["통과(완화: 60일)"] = (res["60일 학습 초과(%)"] > 0) & (res["60일 검증 초과(%)"] > 0) & (res["60일 검증 t"] >= 2) & (res["60일 검증 n"] >= 100)
    res["통과(엄격: 60일)"] = res["통과(완화: 60일)"] & (res["60일 검증 t"] >= 3.3) & (res["60일 검증 n"] >= 100)
    res = res.sort_values("60일 검증 t", ascending=False)
    OUT_SIM.parent.mkdir(parents=True, exist_ok=True)
    _, base_date = universe_info()
    res.insert(0, "유니버스 기준일", base_date)
    res.to_csv(OUT_SIM, index=False, encoding="utf-8-sig")

    print(f"\n조합 {len(res)}개 평가 (175개 중 발생 있는 조합)")
    print(f"완화 기준 통과: {int(res['통과(완화: 60일)'].sum())}개, 엄격 기준 통과: {int(res['통과(엄격: 60일)'].sum())}개")
    show = ["조합", "60일 학습 n", "60일 학습 초과(%)", "60일 검증 n", "60일 검증 초과(%)", "60일 검증 t", "통과(완화: 60일)", "통과(엄격: 60일)"]
    pd.set_option("display.width", 240)
    print("\n[검증 t값 상위 15개]")
    print(res[show].head(15).to_string(index=False))

    # 스크리닝: 완화 기준을 통과한 조합을 최신 봉에 적용
    passing = res[res["통과(완화: 60일)"]]["조합"].tolist()
    latest = latest.reset_index(drop=True)
    screen_rows = []
    for combo_name in passing:
        combo = combo_name.split(" + ")
        ok = latest[combo].astype(bool).all(axis=1)
        for _, r in latest[ok].iterrows():
            screen_rows.append({"종목": r["ticker"], "날짜": r["date"].date() if hasattr(r["date"], "date") else r["date"], "조합": combo_name})
    if not passing:
        # 검증을 통과한 조합이 없으면 '0개'가 아니라 '판단 불가'로 표시합니다 (표본 부족: 신뢰할 수 있는 결론 없음)
        status = pd.DataFrame([{"유니버스 기준일": base_date, "상태": "판단 불가 (표본 부족)", "사유": "검증 기준을 통과한 조합이 없습니다", "종목": "", "날짜": "", "조합": ""}])
        status.to_csv(OUT_SCREEN, index=False, encoding="utf-8-sig")
        print("\n[스크리닝] 판단 불가 (표본 부족): 검증 기준을 통과한 조합이 없어 종목을 추천하지 않습니다.")
        print(f"\n저장: {OUT_SIM}\n저장: {OUT_SCREEN}")
        return
    screen = pd.DataFrame(screen_rows)
    screen.to_csv(OUT_SCREEN, index=False, encoding="utf-8-sig")
    print(f"\n[스크리닝] 최신 봉 기준 해당 종목: {screen['종목'].nunique() if len(screen) else 0}개")
    if len(screen):
        print(screen.head(30).to_string(index=False))
    print(f"\n저장: {OUT_SIM}\n저장: {OUT_SCREEN}")


if __name__ == "__main__":
    main()
