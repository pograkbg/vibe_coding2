"""종합 점수 워크포워드 검증 (확대 유니버스).

- 유니버스: 미국 대형주·ETF 50개 (섹터 분산). 국내는 검증 대상에서 제외했습니다.
- 방식: 연도별 테스트 구간마다, 그 이전 데이터(학습)에서 IC가 가장 좋은 기술/시장 비율을 고르고,
  테스트 구간에서 그 선택이 유지되는지 봅니다. 모든 테스트 구간을 이어 붙인 것이 '순수 외표본' 결과입니다.
- 통계: IC는 날짜별 값을 월 단위로 평균낸 뒤 t값을 계산합니다 (날짜 간 겹침으로 인한 과대 유의성을 줄이기 위해).
- 애널리스트 항목은 과거 이력이 없어서 제외합니다 (scripts/snapshot_analyst.py로 매일 저장).

실행:  python scripts/walkforward_composite.py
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

US_UNIVERSE = [
    "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA",
    "BRK-B", "JPM", "V", "MA", "UNH", "LLY", "XOM", "CVX", "JNJ", "PG",
    "KO", "PEP", "WMT", "COST", "HD", "MCD", "NKE", "DIS", "NFLX", "ADBE",
    "CRM", "ORCL", "CSCO", "INTC", "AMD", "QCOM", "TXN", "IBM", "GS", "MS",
    "BAC", "WFC", "BA", "CAT", "GE", "HON", "UPS", "LMT", "MRK", "PFE",
]
KR_UNIVERSE = [
    "005930", "000660", "035420", "005380", "051910", "068270", "207940", "006400", "000270", "005490",
    "035720", "028260", "105560", "055550", "086790", "012330", "032830", "003550", "017670", "030200",
    "096770", "010130", "011200", "316140", "024110", "009150", "000720", "138040", "034730", "066570",
    "069500",
]
# 검증 대상은 미국 종목만 사용합니다 (국내는 검증에서 제외). KR_UNIVERSE는 참고용으로만 둡니다.
UNIVERSE = [("US", c) for c in US_UNIVERSE]
TECH_SHARES = [0.0, 0.3, 0.5, 0.6, 50 / 70, 0.8, 1.0]  # 기술 비율 (나머지는 시장)
FOLDS = [
    ("2023", "2023-01-01", "2023-12-31"),
    ("2024", "2024-01-01", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("2026", "2026-01-01", "2026-12-31"),
]
# 글로벌 충격 구간은 학습과 검증 모두에서 제외합니다 (구간별 사유를 함께 적음)
EXCLUDE_WINDOWS = [
    ("2020-02-15", "2020-04-30", "코로나19 폭락"),
    ("2025-03-25", "2025-05-15", "관세(무역 전쟁) 충격"),
]
REPORT = ROOT / "reports" / "walkforward_composite.csv"


def drop_event_windows(data: pd.DataFrame) -> pd.DataFrame:
    keep = pd.Series(True, index=data.index)
    for start, end, _ in EXCLUDE_WINDOWS:
        keep &= ~((data["date"] >= start) & (data["date"] <= end))
    return data[keep]


def regime_table(data: pd.DataFrame) -> pd.DataFrame:
    """시장 항목은 시계열로 평가: 상승 구간(mkt>=0)과 하락 구간(mkt<0)의 이후 평균 수익(원수익률)."""
    rows = []
    for h in bc.HORIZONS:
        col = f"fwd{h}"
        d = data.dropna(subset=[col])
        on = d.loc[d["mkt"] >= 0, col].mean() * 100
        off = d.loc[d["mkt"] < 0, col].mean() * 100
        rows.append({"보유일": h, "상승 구간 평균(%)": round(on, 2), "하락 구간 평균(%)": round(off, 2), "차이(%p)": round(on - off, 2)})
    return pd.DataFrame(rows)


def per_date_ic(d: pd.DataFrame, score: pd.Series, h: int) -> pd.Series:
    col = f"fwd{h}_dm"
    tmp = pd.DataFrame({"date": d["date"], "score": score, "y": d[col]}).dropna()
    return tmp.groupby("date").apply(lambda g: g["score"].rank().corr(g["y"].rank()), include_groups=False)


def per_date_spread(d: pd.DataFrame, score: pd.Series, h: int) -> pd.Series:
    col = f"fwd{h}_dm"
    tmp = pd.DataFrame({"date": d["date"], "score": score, "y": d[col]}).dropna()
    out = {}
    for dt, g in tmp.groupby("date"):
        pct = g["score"].rank(pct=True)
        out[dt] = (g.loc[pct >= 2 / 3, "y"].mean() - g.loc[pct <= 1 / 3, "y"].mean()) * 100
    return pd.Series(out)


def monthly_t(series: pd.Series) -> tuple[float, float]:
    """월 평균 시리즈의 평균과 t값."""
    monthly = series.dropna().groupby(series.dropna().index.to_period("M")).mean()
    if len(monthly) < 3 or monthly.std() == 0:
        return float("nan"), float("nan")
    return float(monthly.mean()), float(monthly.mean() / monthly.std() * np.sqrt(len(monthly)))


def score_for(data: pd.DataFrame, wt: float) -> pd.Series:
    return wt * data["tech"] + (1 - wt) * data["mkt"]


def main() -> None:
    bc.UNIVERSE = UNIVERSE
    data = drop_event_windows(bc.build_dataset())
    print(f"표본: {data['ticker'].nunique()}개 종목, {data['date'].nunique()}개 날짜 (글로벌 충격 구간 제외)", flush=True)
    for start, end, why in EXCLUDE_WINDOWS:
        print(f"  제외: {start} ~ {end} ({why})", flush=True)

    print("\n[시장 항목 시계열 검증: 상승 구간 vs 하락 구간의 이후 평균 수익 (원수익률)]")
    print(regime_table(data).to_string(index=False))
    print("\n※ 시장 항목은 같은 날짜의 종목 간 순위를 바꾸지 못하므로(미국만 볼 때), 위 시계열 표로 따로 평가합니다.")

    rows = []
    oos_ic: dict[float, list[pd.Series]] = {w: [] for w in TECH_SHARES}
    oos_sp: dict[float, list[pd.Series]] = {w: [] for w in TECH_SHARES}
    chosen_rows = []

    for label, start, end in FOLDS:
        test_mask = (data["date"] >= start) & (data["date"] <= end)
        train_mask = data["date"] < start
        train, test = data[train_mask], data[test_mask]
        if train["date"].nunique() < 250 or test.empty:
            print(f"건너뜀: {label} (학습 {train['date'].nunique()}일)", flush=True)
            continue

        # 학습 구간에서 IC(60일)가 가장 좋은 기술 비율 선택
        train_ic = {w: per_date_ic(train, score_for(train, w), 60).mean() for w in TECH_SHARES}
        best = max(train_ic, key=lambda w: (-np.inf if np.isnan(train_ic[w]) else train_ic[w]))
        chosen_rows.append({"테스트 연도": label, "선택 기술 비율": round(best, 2), "학습 IC(60일)": round(train_ic[best], 4)})

        for w in TECH_SHARES:
            score = score_for(test, w)
            for h in (20, 60):
                ic_s = per_date_ic(test, score, h)
                sp_s = per_date_spread(test, score, h)
                rows.append(
                    {
                        "테스트 연도": label,
                        "기술 비율": round(w, 2),
                        "보유일": h,
                        "IC": round(ic_s.mean(), 4),
                        "스프레드(%p)": round(sp_s.mean(), 2),
                    }
                )
                if h == 60:
                    oos_ic[w].append(ic_s)
                    oos_sp[w].append(sp_s)

    result = pd.DataFrame(rows)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(REPORT, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    print("\n[연도별 외표본 성과, 보유 60일]")
    print(result[result["보유일"] == 60].pivot_table(index="기술 비율", columns="테스트 연도", values="IC").round(4).to_string())
    print("\n[연도별 외표본 스프레드(%p), 보유 60일]")
    print(result[result["보유일"] == 60].pivot_table(index="기술 비율", columns="테스트 연도", values="스프레드(%p)").round(2).to_string())

    print("\n[학습 구간에서 고른 비율]")
    print(pd.DataFrame(chosen_rows).to_string(index=False))

    print("\n[전체 외표본 요약 (테스트 연도를 이어 붙임, 월 단위 t값)]")
    summary = []
    for w in TECH_SHARES:
        if not oos_ic[w]:
            continue
        ic_all = pd.concat(oos_ic[w])
        sp_all = pd.concat(oos_sp[w])
        ic_m, ic_t = monthly_t(ic_all)
        sp_m, sp_t = monthly_t(sp_all)
        summary.append(
            {
                "기술 비율": round(w, 2),
                "IC 평균": round(ic_all.mean(), 4),
                "IC 월평균 t": round(ic_t, 2),
                "스프레드 평균(%p)": round(sp_all.mean(), 2),
                "스프레드 월평균 t": round(sp_t, 2),
            }
        )
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\n저장: {REPORT}")


if __name__ == "__main__":
    main()
