"""테스트용 합성 OHLCV 생성기 (네트워크 불필요, 시드 고정으로 재현 가능)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_ohlcv(n: int = 300, seed: int = 0, start: str = "2024-01-01", start_price: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.02, n)
    close = start_price * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.01, n)))
    volume = rng.integers(100_000, 300_000, n).astype(float)
    idx = pd.bdate_range(start, periods=n, name="date")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def flat_frame(n: int, price: float = 100.0, volume: float = 100.0) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", periods=n, name="date")
    return pd.DataFrame(
        {
            "open": price,
            "high": price + 0.5,
            "low": price - 0.5,
            "close": price,
            "volume": volume,
        },
        index=idx,
        dtype=float,
    )
