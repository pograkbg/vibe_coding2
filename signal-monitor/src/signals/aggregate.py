"""중복(교집합) 집계.

- matched_count: 판정 윈도우 안에서 발생한 시그널 개수
- family_count:  발생한 시그널이 속한 서로 다른 패밀리 개수 (기본 집계 기준)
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


def confluence(results: dict[str, pd.DataFrame], families: dict[str, str], window: int = 1) -> pd.DataFrame:
    """날짜별 matched_count, family_count를 반환합니다."""
    _check_window(window)
    if not results:
        raise ValueError("집계할 시그널 결과가 없습니다")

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


def snapshot(
    results: dict[str, pd.DataFrame],
    families: dict[str, str],
    window: int = 1,
    names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """마지막 봉 기준 중복 요약. matched 항목에는 윈도우 안 가장 최근 발생일과 근거 문구가 들어갑니다."""
    conf = confluence(results, families, window)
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
                "date": dt,
                "note": str(r["note"].loc[dt]),
            }
        )

    return {
        "as_of": conf.index[-1],
        "matched_count": int(last["matched_count"]),
        "family_count": int(last["family_count"]),
        "matched": matched,
    }
