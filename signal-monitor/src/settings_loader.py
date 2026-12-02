"""전역 설정(settings.json)과 투자 기간 프로파일(profiles.json) 로더 (PRD v2 §5, FR-1).

- 파일이 없으면 내장 기본값으로 동작합니다.
- 잘못된 값은 경고 로그를 남기고 기본값으로 대체합니다 (한 항목 때문에 전체가 멈추지 않도록).
- 보유 정보(held, entry_price 등)는 watchlist 항목 단위이므로 config.parse_ticker에서 검증합니다.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import CONFIG_DIR, ConfigError

logger = logging.getLogger(__name__)

VALID_MARKETS = ("US", "KR")
VALID_SELL_SCOPES = ("held_only", "all", "none")
VALID_REGIME_MODES = ("off", "label", "suppress")
VALID_REPORT_POLICIES = ("always", "on_match")
VALID_BARS = ("daily", "weekly")

SETTINGS_PATH = CONFIG_DIR / "settings.json"
PROFILES_PATH = CONFIG_DIR / "profiles.json"


@dataclass
class Settings:
    markets: tuple[str, ...] = ("US", "KR")
    horizon_profile: str = "short"
    sell_scope: str = "held_only"
    regime_mode: str = "label"  # 저장만 함. 레짐 계산은 아직 미구현 (PRD v2 §5.4, 다음 단계)
    round_trip_cost_pct: float = 0.2
    request_interval_sec: float = 0.5
    report_send_policy: str = "always"


@dataclass
class Profile:
    name: str
    bar: str  # daily | weekly
    horizons: tuple[int, ...]
    window_days: int
    signal_params: dict[str, dict[str, Any]] = field(default_factory=dict)


DEFAULT_PROFILES: dict[str, Profile] = {
    "short": Profile(
        name="short",
        bar="daily",
        horizons=(5, 10),
        window_days=1,
        signal_params={
            "SELL_STOP_LOSS": {"stop_pct": 0.08},
            "SELL_TRAILING_STOP": {"window": 20, "atr_mult": 2.0},
            "SELL_MA_BREAKDOWN": {"window": 20},
        },
    ),
    "mid": Profile(
        name="mid",
        bar="weekly",
        horizons=(20, 60),
        window_days=5,
        signal_params={
            "MA_GOLDEN_CROSS": {"short": 10, "long": 30},
            "MA_PULLBACK_SUPPORT": {"window": 10},
            "SELL_STOP_LOSS": {"stop_pct": 0.12},
            "SELL_TRAILING_STOP": {"window": 60, "atr_mult": 3.0},
            "SELL_MA_BREAKDOWN": {"window": 10},
        },
    ),
}


def _read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"JSON 형식 오류 ({path}): {exc}") from exc


def _pick(raw: dict[str, Any], key: str, allowed: tuple[str, ...], default: str) -> str:
    value = raw.get(key, default)
    if value not in allowed:
        logger.warning("잘못된 %s(%r)라 기본값 %r을 사용합니다", key, value, default)
        return default
    return value


def _number(raw: dict[str, Any], key: str, default: float, minimum: float = 0.0) -> float:
    value = raw.get(key, default)
    try:
        out = float(value)
    except (TypeError, ValueError):
        out = float("nan")
    if not out >= minimum:
        logger.warning("잘못된 %s(%r)라 기본값 %s을 사용합니다", key, value, default)
        return default
    return out


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    data = _read_json(Path(path))
    if data is None:
        logger.warning("설정 파일이 없어 기본값을 사용합니다: %s", path)
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"settings.json 최상위는 객체여야 합니다: {path}")

    raw_markets = data.get("markets", list(Settings.markets))
    markets: list[str] = []
    if isinstance(raw_markets, list):
        for m in raw_markets:
            m_up = str(m).upper()
            if m_up in VALID_MARKETS and m_up not in markets:
                markets.append(m_up)
            else:
                logger.warning("잘못된 시장 값이라 무시합니다: %r", m)
    if not markets:
        logger.warning("사용할 시장이 없어 기본값(US, KR)을 사용합니다")
        markets = list(VALID_MARKETS)

    return Settings(
        markets=tuple(markets),
        horizon_profile=_pick(data, "horizon_profile", tuple(DEFAULT_PROFILES), "short"),
        sell_scope=_pick(data, "sell_scope", VALID_SELL_SCOPES, "held_only"),
        regime_mode=_pick(data, "regime_mode", VALID_REGIME_MODES, "label"),
        round_trip_cost_pct=_number(data, "round_trip_cost_pct", 0.2),
        request_interval_sec=_number(data, "request_interval_sec", 0.5),
        report_send_policy=_pick(data, "report_send_policy", VALID_REPORT_POLICIES, "always"),
    )


def _parse_profile(name: str, raw: Any, fallback: Profile) -> Profile:
    if not isinstance(raw, dict):
        logger.warning("프로파일 형식이 잘못되어 기본값을 사용합니다: %s", name)
        return fallback

    bar = str(raw.get("bar", fallback.bar))
    if bar not in VALID_BARS:
        logger.warning("잘못된 bar(%r)라 기본값을 사용합니다: %s", bar, name)
        bar = fallback.bar

    try:
        horizons = tuple(int(h) for h in raw.get("horizons", fallback.horizons))
        if not horizons or any(h < 1 for h in horizons):
            raise ValueError
    except (TypeError, ValueError):
        logger.warning("잘못된 horizons라 기본값을 사용합니다: %s", name)
        horizons = fallback.horizons

    try:
        window_days = int(raw.get("window_days", fallback.window_days))
        if not 1 <= window_days <= 5:
            raise ValueError
    except (TypeError, ValueError):
        logger.warning("window_days는 1~5여야 합니다. 기본값을 사용합니다: %s", name)
        window_days = fallback.window_days

    signal_params = raw.get("signal_params", fallback.signal_params)
    if not isinstance(signal_params, dict):
        logger.warning("signal_params 형식이 잘못되어 기본값을 사용합니다: %s", name)
        signal_params = fallback.signal_params

    return Profile(name=name, bar=bar, horizons=horizons, window_days=window_days, signal_params=signal_params)


def load_profiles(path: Path = PROFILES_PATH) -> dict[str, Profile]:
    data = _read_json(Path(path))
    if data is None:
        logger.warning("프로파일 파일이 없어 내장 기본값을 사용합니다: %s", path)
        return dict(DEFAULT_PROFILES)
    block = data.get("profiles", data) if isinstance(data, dict) else {}
    if not isinstance(block, dict):
        raise ConfigError(f"profiles.json 형식 오류: {path}")

    profiles: dict[str, Profile] = {}
    for name, fallback in DEFAULT_PROFILES.items():
        profiles[name] = _parse_profile(name, block.get(name), fallback)
    return profiles


def get_profile(name: str, profiles: dict[str, Profile] | None = None) -> Profile:
    profiles = profiles or DEFAULT_PROFILES
    if name not in profiles:
        raise ConfigError(f"알 수 없는 horizon_profile: {name} (가능: {sorted(profiles)})")
    return profiles[name]
