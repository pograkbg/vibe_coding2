"""수집 공통: OHLCV 정규화, 재시도, 디스크 캐시."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from src.config import CACHE_DIR

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


class DataError(Exception):
    """시세 데이터를 얻을 수 없을 때 발생합니다. 종목 단위로 처리됩니다."""


def normalize_ohlcv(df: pd.DataFrame | None) -> pd.DataFrame:
    """컬럼명을 소문자로 통일하고, 날짜 인덱스·숫자형·결측 행을 정리합니다."""
    if df is None or df.empty:
        raise DataError("빈 응답을 받았습니다")

    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).lower() for c in df.columns})

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"필수 컬럼 누락: {missing}")

    out = df[list(REQUIRED_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.index.name = "date"
    if out.empty:
        raise DataError("유효한 봉이 없습니다")
    return out


def cached_fetch(
    key: str,
    fetch_fn: Callable[[], pd.DataFrame],
    *,
    use_cache: bool = True,
    cache_dir: Path = CACHE_DIR,
    ttl_hours: float = 24,
    retries: int = 3,
    backoff: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """캐시가 유효하면 캐시를 사용하고, 아니면 재시도하며 수집합니다."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_key = re.sub(r"[^A-Za-z0-9_.-]", "_", key)
    path = cache_dir / f"{safe_key}.parquet"

    if use_cache and path.exists():
        age_hours = (time.time() - path.stat().st_mtime) / 3600
        if age_hours < ttl_hours:
            try:
                return pd.read_parquet(path)
            except Exception as exc:  # 손상된 캐시는 무시하고 다시 받습니다
                logger.warning("캐시 읽기 실패, 다시 수집합니다 (%s): %s", key, exc)

    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            df = normalize_ohlcv(fetch_fn())
            df.to_parquet(path)
            return df
        except Exception as exc:
            last_exc = exc
            logger.warning("수집 실패 (%s, %d/%d): %s", key, attempt + 1, retries, exc)
            if attempt < retries - 1:
                sleep(backoff * (2**attempt))
    raise DataError(f"{key} 수집 실패: {last_exc}") from last_exc
