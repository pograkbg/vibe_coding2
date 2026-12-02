"""중복(교집합) 집계 (PRD v2 §6.3).

- 매수(buy)와 매도(sell) 시그널을 **방향별로 따로** 집계합니다.
- matched_count / family_count: 매수 시그널 기준 (기존 호환)
- sell_matched_count / sell_family_count: 매도 시그널 기준
- family_count는 같은 패밀리 안의 시그널을 1개로 셉니다 (예: 손절과 트레일링은 risk 패밀리에서 1개).
- 윈도우: 최근 N거래일(당일 포함). 시그널별로 윈도우 안에 한 번이라도 발생하면 포착으로 봅니다.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

MIN_WINDOW = 1
MAX_WINDOW = 5


def _check_window(window: int) -> None:
    if not MIN_WINDOW <= window <= MAX_WINDOW:
        raise ValueError(f"window_days는 {MIN_WINDOW}~{MAX_WINDOW} 사이여야 합니다: {window}")


def _counts(
    results: dict[str, pd.DataFrame],
    families: dict[str, str],
    window: int,
) -> pd.DataFrame:
    """주어진 시그널 집합에 대해 날짜별 matched_count, family_count를 계산합니다."""
    index = next(iter(results.values())).index
    if not results:
        return pd.DataFrame({"matched_count": 0, "family_count": 0}, index=index, dtype=int)

    trig = pd.DataFrame({sid: r["triggered"].astype(bool) for sid, r in results.items()}).astype(int)
    win = trig.rolling(window, min_periods=1).max().astype(bool)

    out = pd.DataFrame(index=win.index)
    out["matched_count"] = win.sum(axis=1).astype(int)

    fam_of = {sid: families.get(sid, "unknown") for sid in win.columns}
    fam_flags: dict[str, pd.Series] = {}
    for fam in sorted(set(fam_of.values())):
        cols = [sid for sid, f in fam_of.items() if f == fam]
        fam_flags[fam] = win[cols].any(axis=1)
    out["family_count"] = pd.DataFrame(fam_flags).sum(axis=1).astype(int)
    return out


def confluence(
    results: dict[str, pd.DataFrame],
    families: dict[str, str],
    window: int = 1,
    directions: dict[str, str] | None = None,
) -> pd.DataFrame:
    """날짜별 집계. directions가 없으면 모든 시그널을 매수로 봅니다."""
    _check_window(window)
    if not results:
        raise ValueError("집계할 시그널 결과가 없습니다")

    directions = directions or {}
    buy = {sid: r for sid, r in results.items() if directions.get(sid, "buy") == "buy"}
    sell = {sid: r for sid, r in results.items() if directions.get(sid, "buy") == "sell"}

    index = next(iter(results.values())).index
    buy_out = _counts(buy, families, window) if buy else pd.DataFrame(
        {"matched_count": 0, "family_count": 0}, index=index, dtype=int
    )
    sell_out = _counts(sell, families, window) if sell else pd.DataFrame(
        {"matched_count": 0, "family_count": 0}, index=index, dtype=int
    )

    out = pd.DataFrame(index=index)
    out["matched_count"] = buy_out["matched_count"].reindex(index).fillna(0).astype(int)
    out["family_count"] = buy_out["family_count"].reindex(index).fillna(0).astype(int)
    out["sell_matched_count"] = sell_out["matched_count"].reindex(index).fillna(0).astype(int)
    out["sell_family_count"] = sell_out["family_count"].reindex(index).fillna(0).astype(int)
    return out


def snapshot(
    results: dict[str, pd.DataFrame],
    families: dict[str, str],
    window: int = 1,
    names: dict[str, str] | None = None,
    directions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """마지막 봉 기준 중복 요약.

    matched 항목에는 윈도우 안 가장 최근 발생일과 근거 문구, direction이 들어갑니다.
    """
    directions = directions or {}
    conf = confluence(results, families, window, directions)
    last = conf.iloc[-1]

    matched: list[dict[str, Any]] = []
    for sid, r in results.items():
        recent = r["triggered"].astype(bool).iloc[-window:]
        if not recent.any():
            continue
        dt = recent[recent].index[-1]
        matched.append(
            {
                "id": sid,
                "name": (names or {}).get(sid, sid),
                "family": families.get(sid, "unknown"),
                "direction": directions.get(sid, "buy"),
                "date": dt,
                "note": str(r["note"].loc[dt]),
            }
        )

    return {
        "as_of": conf.index[-1],
        "matched_count": int(last["matched_count"]),
        "family_count": int(last["family_count"]),
        "sell_matched_count": int(last["sell_matched_count"]),
        "sell_family_count": int(last["sell_family_count"]),
        "matched": matched,
        "buy_matched": [m for m in matched if m["direction"] == "buy"],
        "sell_matched": [m for m in matched if m["direction"] == "sell"],
    }
