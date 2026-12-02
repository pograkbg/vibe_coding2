"""관심종목 저장소: config/watchlist.json 을 웹 화면에서 추가·수정·삭제할 수 있게 합니다.

- 파일은 임시 파일에 쓴 뒤 교체하므로(원자적 쓰기) 저장 중 중단되어도 파일이 깨지지 않습니다.
- 종목별 overrides(시그널 파라미터 덮어쓰기)는 편집 화면에 보이지 않지만 저장 시 보존됩니다.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from src.config import CONFIG_DIR, ConfigError, Ticker, parse_ticker

WATCHLIST_PATH = CONFIG_DIR / "watchlist.json"
POSITION_KEYS = ("held", "entry_price", "entry_date", "take_profit_price")


def _load_items(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"JSON 형식 오류 ({path}): {exc}") from exc
    items = data.get("tickers", []) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ConfigError(f"'tickers'는 목록이어야 합니다 ({path})")
    return [i for i in items if isinstance(i, dict)]


def _write_items(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"tickers": items}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _key(item: dict[str, Any]) -> tuple[str, str]:
    return (str(item.get("market", "")).upper(), str(item.get("ticker", "")).strip().upper())


def _serialize(t: Ticker, overrides: dict | None = None, asset_type: str | None = None) -> dict[str, Any]:
    return {
        "ticker": t.ticker,
        "market": t.market,
        "name": t.name,
        "asset_type": asset_type or t.asset_type,
        "target_price": t.target_price,
        "overrides": overrides or {},
        "enabled": t.enabled,
    }


def _clean_target(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if math.isnan(float(value)):
            return None
    except (TypeError, ValueError):
        return None
    return float(value) if float(value) > 0 else None


def make_ticker(market: str, code: str, name: str = "", target_price: float | None = None) -> Ticker:
    """입력값을 검증해 Ticker를 만듭니다. 형식이 잘못되면 ValueError."""
    t = parse_ticker(
        {
            "ticker": code,
            "market": market,
            "name": name or code,
            "target_price": _clean_target(target_price),
            "enabled": True,
        }
    )
    if t is None:
        raise ValueError("종목 코드 또는 시장이 올바르지 않습니다 (국내는 6자리 숫자, 미국은 심볼)")
    return t


def list_tickers(path: Path = WATCHLIST_PATH) -> list[Ticker]:
    """비활성 종목을 포함한 전체 목록 (검증 실패 항목은 제외)."""
    out = []
    for item in _load_items(path):
        t = parse_ticker(item)
        if t is not None:
            out.append(t)
    return out


def add_ticker(path: Path, ticker: Ticker) -> None:
    items = _load_items(path)
    if any(_key(i) == (ticker.market, ticker.ticker) for i in items):
        raise ValueError(f"이미 등록된 종목입니다: {ticker.market} {ticker.ticker}")
    items.append(_serialize(ticker))
    _write_items(path, items)


def save_edits(path: Path, rows: list[dict[str, Any]]) -> None:
    """편집 화면의 전체 목록을 저장합니다. rows에 없는 기존 종목은 삭제된 것으로 봅니다.

    rows 각 항목: market, ticker, name, target_price, enabled
    """
    existing = {_key(i): i for i in _load_items(path)}
    out: list[dict[str, Any]] = []
    errors: list[str] = []
    for row in rows:
        market = str(row.get("market", "")).upper()
        code = str(row.get("ticker", "")).strip().upper()
        base = existing.get((market, code), {})
        item = {
            **base,
            "ticker": code,
            "market": market,
            "name": row.get("name") or code,
            "target_price": _clean_target(row.get("target_price")),
            "enabled": bool(row.get("enabled", True)),
        }
        t = parse_ticker(item)
        if t is None:
            errors.append(f"{market} {code}")
            continue
        saved = _serialize(t, overrides=base.get("overrides"), asset_type=base.get("asset_type"))
        # 보유 정보(선택 입력)는 편집 화면에 없어도 저장 시 보존합니다
        for key in POSITION_KEYS:
            if key in base:
                saved[key] = base[key]
        out.append(saved)
    if errors:
        raise ValueError(f"형식이 잘못된 항목이 있어 저장하지 않았습니다: {', '.join(errors)}")
    _write_items(path, out)
