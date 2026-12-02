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


def is_korean(text: str) -> bool:
    """한글 음절이 하나라도 있으면 이미 한국어 제목으로 봅니다 (번역하지 않음)."""
    return any("가" <= ch <= "힣" for ch in text)


def _free_translate(text: str) -> str:
    """무료 번역 (MyMemory, deep-translator 경유). 일일 사용량 제한이 있고 비공식 경로입니다."""
    from deep_translator import MyMemoryTranslator

    return MyMemoryTranslator(source="en-GB", target="ko-KR").translate(text)


def translate_titles(titles: list[str], translate=None, pause: float = 0.3) -> list[str]:
    """제목을 한국어로 번역합니다. 한글이거나 번역에 실패하면 원문을 그대로 둡니다.

    번역 서비스가 한 번이라도 실패하면, 같은 배치의 나머지 제목은 더 요청하지 않고 원문을 씁니다
    (실패할 때마다 재시도하면 요청만 쌓이기 때문입니다). 성공한 호출 사이에는 pause초를 둡니다.
    """
    import time

    translate = translate or _free_translate
    out: list[str] = []
    service_ok = True
    for title in titles:
        if not title or is_korean(title) or not service_ok:
            out.append(title)
            continue
        try:
            translated = translate(title)
            out.append(translated or title)
        except Exception as exc:  # 번역 실패가 뉴스 표시를 막지 않도록 원문으로 대체
            logger.warning("뉴스 번역 실패, 이번 배치는 원문 사용: %s", exc)
            out.append(title)
            service_ok = False
            continue
        if pause > 0:
            time.sleep(pause)
    return out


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
