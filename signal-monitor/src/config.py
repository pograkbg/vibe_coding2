"""설정 로더: 관심 종목(watchlist.json)과 시그널 설정(signals.json).

파일이 없거나 필드가 누락되어도 기본값으로 동작하며, 잘못된 항목은 경고 후 건너뜁니다.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.signals.base import FAMILIES

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
LOG_DIR = PROJECT_ROOT / "logs"
REPORT_DIR = PROJECT_ROOT / "reports"

VALID_MARKETS = ("US", "KR")


class ConfigError(Exception):
    """설정 파일 자체를 읽을 수 없을 때 발생합니다 (개별 항목 오류는 경고 후 건너뜀)."""


@dataclass
class Ticker:
    ticker: str
    market: str
    name: str
    asset_type: str = "stock"
    target_price: float | None = None
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    enabled: bool = True
    # 보유 정보 (선택 입력, PRD v2 §5.2)
    held: bool = False
    entry_price: float | None = None
    entry_date: str | None = None
    take_profit_price: float | None = None


@dataclass
class SignalSetting:
    id: str
    enabled: bool
    family: str
    params: dict[str, Any]


def parse_ticker(item: Any) -> Ticker | None:
    """watchlist 항목 1개를 검증해 Ticker로 변환합니다. 잘못되면 None (경고 로그)."""
    if not isinstance(item, dict):
        logger.warning("watchlist 항목이 객체가 아니어서 건너뜁니다: %r", item)
        return None

    code = str(item.get("ticker") or "").strip()
    market = str(item.get("market") or "").strip().upper()

    if not code:
        logger.warning("ticker 값이 없어서 건너뜁니다: %r", item)
        return None
    if market not in VALID_MARKETS:
        logger.warning("잘못된 market(%r)이라 건너뜁니다: %s", market, code)
        return None
    if market == "KR" and not re.fullmatch(r"\d{6}", code):
        logger.warning("국내 종목코드는 6자리 숫자여야 합니다. 건너뜁니다: %s", code)
        return None
    if market == "US":
        code = code.upper()

    target = item.get("target_price")
    if target is not None:
        try:
            target = float(target)
            if target <= 0:
                raise ValueError
        except (TypeError, ValueError):
            logger.warning("target_price가 올바르지 않아 무시합니다: %s=%r", code, item.get("target_price"))
            target = None

    overrides = item.get("overrides") or {}
    if not isinstance(overrides, dict):
        logger.warning("overrides 형식이 올바르지 않아 무시합니다: %s", code)
        overrides = {}

    asset_type = str(item.get("asset_type") or "stock").lower()
    if asset_type not in ("stock", "etf"):
        asset_type = "stock"

    held = item.get("held", False)
    if not isinstance(held, bool):
        logger.warning("held 값이 true/false가 아니어서 false로 처리합니다: %s=%r", code, held)
        held = False

    entry_price = _positive_float(item.get("entry_price"), "entry_price", code)
    take_profit = _positive_float(item.get("take_profit_price"), "take_profit_price", code)

    entry_date = item.get("entry_date")
    if entry_date is not None:
        try:
            entry_date = pd.Timestamp(entry_date).date().isoformat()
        except (ValueError, TypeError):
            logger.warning("entry_date 형식이 잘못되어 무시합니다: %s=%r", code, entry_date)
            entry_date = None

    return Ticker(
        ticker=code,
        market=market,
        name=str(item.get("name") or code),
        asset_type=asset_type,
        target_price=target,
        overrides=overrides,
        enabled=bool(item.get("enabled", True)),
        held=held,
        entry_price=entry_price,
        entry_date=entry_date,
        take_profit_price=take_profit,
    )


def _positive_float(value: Any, key: str, code: str) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        out = -1.0
    if not out > 0:
        logger.warning("%s 값이 올바르지 않아 무시합니다: %s=%r", key, code, value)
        return None
    return out


def load_watchlist(path: Path = CONFIG_DIR / "watchlist.json") -> list[Ticker]:
    """활성화된 관심 종목 목록을 반환합니다. 중복 종목은 첫 항목만 사용합니다."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"관심 종목 파일이 없습니다: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"JSON 형식 오류 ({path}): {exc}") from exc

    items = data.get("tickers", []) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ConfigError(f"'tickers'는 목록이어야 합니다 ({path})")

    tickers: list[Ticker] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        ticker = parse_ticker(item)
        if ticker is None or not ticker.enabled:
            continue
        key = (ticker.market, ticker.ticker)
        if key in seen:
            logger.warning("중복 종목이라 건너뜁니다: %s %s", ticker.market, ticker.ticker)
            continue
        seen.add(key)
        tickers.append(ticker)
    return tickers


def load_signal_settings(path: Path, registry: dict[str, type]) -> dict[str, SignalSetting]:
    """등록된 모든 시그널에 대해 설정을 병합합니다.

    파일이 없으면 코드의 기본값을 사용합니다. 파일에 없는 시그널은 기본값(활성화)으로 동작합니다.
    """
    path = Path(path)
    raw_signals: dict[str, Any] = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"JSON 형식 오류 ({path}): {exc}") from exc
        block = data.get("signals", {}) if isinstance(data, dict) else {}
        raw_signals = block if isinstance(block, dict) else {}
    else:
        logger.warning("시그널 설정 파일이 없어 기본값을 사용합니다: %s", path)

    for unknown in set(raw_signals) - set(registry):
        logger.warning("알 수 없는 시그널 ID라 무시합니다: %s", unknown)

    settings: dict[str, SignalSetting] = {}
    for sid, cls in registry.items():
        raw = raw_signals.get(sid)
        if not isinstance(raw, dict):
            raw = {}
        params = dict(cls.default_params)
        user_params = raw.get("params")
        if isinstance(user_params, dict):
            params.update(user_params)
        family = raw.get("family", cls.family)
        if family not in FAMILIES:
            logger.warning("잘못된 family(%r)라 기본값을 사용합니다: %s", family, sid)
            family = cls.family
        settings[sid] = SignalSetting(
            id=sid,
            enabled=bool(raw.get("enabled", True)),
            family=family,
            params=params,
        )
    return settings
