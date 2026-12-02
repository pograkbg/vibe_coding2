"""시그널 인터페이스와 레지스트리.

모든 시그널은 같은 인덱스(날짜)를 가진 DataFrame을 반환합니다.
- triggered: bool  — 해당 봉에 시그널이 발생했는지
- value:     float — 근거 수치 (예: RSI 값, 이격률)
- note:      str   — 사람이 읽는 요약 (예: "RSI 28.4")

룩어헤드 방지: 봉 t의 결과는 t 이전(포함) 데이터만 사용해야 합니다 (tests/test_lookahead.py에서 검증).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import pandas as pd

FAMILIES = ("momentum", "trend", "volume", "flow", "valuation", "event", "risk")
DIRECTIONS = ("buy", "sell")
REGISTRY: dict[str, type["Signal"]] = {}


class Signal(ABC):
    id: ClassVar[str]
    name: ClassVar[str]
    family: ClassVar[str]
    direction: ClassVar[str] = "buy"  # buy: 진입 조건, sell: 청산·경고 조건
    default_params: ClassVar[dict[str, Any]] = {}

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = {**self.default_params, **(params or {})}

    @abstractmethod
    def compute(self, df: pd.DataFrame, ctx: dict[str, Any] | None = None) -> pd.DataFrame:
        """df: 날짜 인덱스, open/high/low/close/volume 컬럼 (수정주가).
        ctx: 종목 단위 부가 정보 (예: target_price)."""

    @staticmethod
    def _result(triggered: pd.Series, value: pd.Series, note: pd.Series) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "triggered": triggered.fillna(False).astype(bool),
                "value": value.astype(float),
                "note": note.astype(str),
            },
            index=triggered.index,
        )


def register(cls: type[Signal]) -> type[Signal]:
    if not getattr(cls, "id", None) or not getattr(cls, "family", None):
        raise TypeError(f"{cls.__name__}: id와 family는 필수입니다")
    if cls.family not in FAMILIES:
        raise ValueError(f"{cls.id}: 알 수 없는 family {cls.family}")
    if cls.direction not in DIRECTIONS:
        raise ValueError(f"{cls.id}: 알 수 없는 direction {cls.direction}")
    if cls.id in REGISTRY:
        raise ValueError(f"시그널 ID 중복: {cls.id}")
    REGISTRY[cls.id] = cls
    return cls
