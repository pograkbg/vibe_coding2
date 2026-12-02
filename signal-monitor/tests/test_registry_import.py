"""레지스트리 등록 회귀 테스트.

CLI(run_daily)는 다른 테스트가 먼저 import하지 않은 상태에서 시작하므로,
새 프로세스에서 패키지만 import했을 때 모든 시그널이 등록되는지 확인합니다.
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_package_import_registers_all_buy_and_sell_signals():
    code = (
        "import src.signals\n"
        "from src.signals.base import REGISTRY\n"
        "need = {'RSI_REBOUND','MACD_BULL_CROSS','MA_GOLDEN_CROSS','MA_PULLBACK_SUPPORT','BREAKOUT_20D',"
        "'VOLUME_SPIKE','TARGET_PRICE_HIT','SELL_STOP_LOSS','SELL_TRAILING_STOP','SELL_MA_BREAKDOWN',"
        "'SELL_MACD_BEAR_CROSS','SELL_TARGET_REACHED'}\n"
        "missing = need - set(REGISTRY)\n"
        "assert not missing, missing\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
