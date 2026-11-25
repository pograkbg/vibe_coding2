"""룩어헤드 방지 검증: 전체 데이터로 계산한 결과의 앞부분은, 앞부분 데이터만으로 계산한 결과와 같아야 합니다.

미래 데이터를 참조하는 구현이 있으면 이 테스트가 실패합니다 (PRD §8.1).
"""

import pandas as pd
import pytest

from src.signals.base import REGISTRY
from tests.helpers import make_ohlcv

CUT = 200


@pytest.mark.parametrize("sid", sorted(REGISTRY))
def test_signal_at_time_t_uses_only_data_up_to_t(sid):
    full = make_ohlcv(300, seed=7)
    prefix = full.iloc[:CUT]
    cls = REGISTRY[sid]
    ctx = {"target_price": 95.0}

    out_full = cls().compute(full, ctx).iloc[:CUT]
    out_prefix = cls().compute(prefix, ctx)

    pd.testing.assert_series_equal(out_full["triggered"], out_prefix["triggered"], check_names=False)
    pd.testing.assert_series_equal(out_full["value"], out_prefix["value"], check_names=False)


def test_future_price_change_does_not_alter_past_signals():
    base = make_ohlcv(300, seed=11)
    shocked = base.copy()
    shocked.iloc[CUT:, shocked.columns.get_loc("close")] *= 3.0
    shocked.iloc[CUT:, shocked.columns.get_loc("high")] *= 3.0

    for sid, cls in REGISTRY.items():
        a = cls().compute(base, {"target_price": 95.0}).iloc[:CUT]["triggered"]
        b = cls().compute(shocked, {"target_price": 95.0}).iloc[:CUT]["triggered"]
        assert a.equals(b), sid
