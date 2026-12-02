"""주요 뉴스 (Yahoo Finance via yfinance, 참고용).

- yfinance의 뉴스 응답 형식은 버전마다 다릅니다. 두 형식을 모두 읽어 같은 모양으로 바꿉니다.
- 네트워크 호출은 fetch_news 한 곳에만 있고, normalize_news와 format_ago는 순수 함수입니다.
- 항목별 실패는 빈 목록으로 처리하며, 화면 전체를 멈추지 않습니다.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


def _parse_time(value: Any) -> datetime | None:
    """유닉스 초, 또는 ISO 문자열을 timezone 포함 datetime으로 바꿉니다."""
    if value is None:
        return None
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        text = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError, OSError):
        return None


def _from_item(item: dict[str, Any]) -> dict[str, Any] | None:
    """새 형식(content 아래에 중첩)과 옛 형식(평평한 구조)을 모두 처리합니다."""
    content = item.get("content") if isinstance(item.get("content"), dict) else item

    title = content.get("title")
    if not title:
        return None

    url = None
    for key in ("canonicalUrl", "clickThroughUrl"):
        obj = content.get(key)
        if isinstance(obj, dict) and obj.get("url"):
            url = obj["url"]
            break
    url = url or content.get("link")

    provider = content.get("provider")
    publisher = (
        provider.get("displayName") if isinstance(provider, dict) else None
    ) or content.get("publisher") or "출처 미상"

    published = _parse_time(content.get("pubDate")) or _parse_time(content.get("providerPublishTime"))
    return {"title": str(title), "url": url, "publisher": str(publisher), "published": published}


def normalize_news(items: list[dict[str, Any]] | None, limit: int = 9) -> list[dict[str, Any]]:
    """뉴스 목록을 표준 형태로 바꾸고, 제목 중복을 제거한 뒤 최신순으로 limit개만 남깁니다."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for raw in items or []:
        if not isinstance(raw, dict):
            continue
        row = _from_item(raw)
        if row is None or row["title"] in seen:
            continue
        seen.add(row["title"])
        out.append(row)
    out.sort(key=lambda r: r["published"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return out[:limit]


def format_ago(published: datetime | None, now: datetime | None = None) -> str:
    """'3시간 전' 같은 상대 시간 표기. 시간을 모르면 '시간 미상'."""
    if published is None:
        return "시간 미상"
    now = now or datetime.now(timezone.utc)
    seconds = (now - published).total_seconds()
    if seconds < 0:
        return "방금"
    if seconds < 3600:
        return f"{max(int(seconds // 60), 1)}분 전"
    if seconds < 86400:
        return f"{int(seconds // 3600)}시간 전"
    return f"{int(seconds // 86400)}일 전"


def fetch_news(symbols: list[str]) -> list[dict[str, Any]]:
    """여러 심볼의 뉴스를 모아 정규화합니다. 실패한 심볼은 건너뜁니다."""
    import yfinance as yf

    items: list[dict[str, Any]] = []
    for symbol in symbols:
        try:
            items.extend(yf.Ticker(symbol).news or [])
        except Exception as exc:  # 항목 단위 격리
            logger.warning("뉴스 조회 실패: %s (%s)", symbol, exc)
    return normalize_news(items)
