"""HTML 표 이메일 리포트 생성과 Gmail SMTP 발송 (PRD v2 FR-5, 2차 단계).

- 모든 CSS는 인라인으로 작성합니다 (<style> 블록은 Gmail 등에서 제거될 수 있음).
- 비밀정보(SMTP_USER, SMTP_APP_PASSWORD, MAIL_TO)는 환경변수 또는 프로젝트의 .env에서만 읽습니다. 코드에 하드코딩하지 않습니다.
- 발송 자체와 HTML 생성은 분리되어 있어, HTML 생성은 네트워크 없이 테스트할 수 있습니다.
"""

from __future__ import annotations

import html
import logging
import os
import smtplib
from datetime import date
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from src.pipeline import TickerResult
from src.settings_loader import Profile

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
PREVIEW_PATH = PROJECT_ROOT / "reports" / "preview.html"
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465
DISCLAIMER = (
    "본 리포트는 투자 권유가 아닌 기술적 분석 참고 자료입니다. 과거 통계는 미래 수익을 보장하지 않습니다. "
    "매도 시그널은 청산 조건 충족 알림이며, 실제 매매 판단과 책임은 사용자에게 있습니다."
)

# 인라인 스타일 (Gmail 호환을 위해 모두 인라인)
S_WRAP = "font-family:'Malgun Gothic',Arial,sans-serif;color:#222;background:#ffffff;margin:0;padding:12px;"
S_TITLE = "font-size:18px;font-weight:bold;margin:0 0 8px 0;"
S_SUMMARY = "font-size:13px;color:#444;margin:0 0 12px 0;line-height:1.6;"
S_TABLE = "width:100%;max-width:720px;border-collapse:collapse;font-size:12px;"
S_TH = "background:#f2f4f7;border:1px solid #d0d5dd;padding:6px 4px;text-align:left;font-weight:bold;"
S_TD = "border:1px solid #d0d5dd;padding:6px 4px;vertical-align:top;word-break:break-word;"
S_TAG = "display:inline-block;padding:1px 6px;border-radius:4px;font-size:11px;margin:1px 2px 1px 0;"
S_FOOT = "font-size:11px;color:#666;margin-top:14px;line-height:1.5;"


class EmailError(Exception):
    """SMTP 설정 누락이나 발송 실패."""


def load_env(path: Path | None = None) -> None:
    """.env 파일을 읽어 환경변수에 넣습니다. 이미 설정된 환경변수는 덮어쓰지 않습니다.

    path를 생략하면 호출 시점의 ENV_PATH를 씁니다 (테스트에서 경로를 바꿀 수 있도록).
    """
    path = path or ENV_PATH
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def should_send(results: list[TickerResult], policy: str) -> bool:
    """발송 정책 (PRD v2 FR-5): always는 항상, on_match는 포착 종목이 있을 때만 발송."""
    if policy == "always":
        return True
    return any(r.snapshot["matched_count"] > 0 or r.snapshot["sell_matched_count"] > 0 for r in results)


def _esc(value: Any) -> str:
    return html.escape(str(value))


def _price(value: float, currency: str) -> str:
    return f"${value:,.2f}" if currency == "USD" else f"₩{value:,.0f}"


def _tag(text: str, color: str) -> str:
    return f'<span style="{S_TAG}background:{color};color:#fff;">{_esc(text)}</span>'


def _stat_text(res: TickerResult, sid: str, direction: str) -> str:
    horizon = res.horizons[-1]
    row = res.stats[(res.stats["signal_id"] == sid) & (res.stats["horizon_days"] == horizon)]
    if row.empty or row.iloc[0]["n"] == 0:
        return "발생 없음"
    r = row.iloc[0]
    label = "회피" if direction == "sell" else "초과"
    hold = "홀드아웃 ✔" if r["holdout_ok"] else "홀드아웃 ✘"
    text = f"{label} {r['excess_pct']:+.2f}%p (n={int(r['n'])}, {hold})"
    if r["small_sample"]:
        text += " · 표본 부족"
    return text


def _sort_key(res: TickerResult) -> tuple:
    snap = res.snapshot
    return (
        0 if snap["sell_family_count"] > 0 else 1,  # 매도 신호가 있는 종목 먼저
        -snap["family_count"],
        -snap["matched_count"],
        res.ticker.name,
    )


def _row_html(res: TickerResult) -> str:
    snap = res.snapshot
    t = res.ticker

    name_cell = f"{_esc(t.name)}<br><span style='color:#666;'>({_esc(t.ticker)})</span>"
    held_cell = f"{_esc(t.market)}<br>{'보유' if t.held else '미보유'}"

    buy_cell = f"패밀리 {snap['family_count']}개 / 시그널 {snap['matched_count']}개"
    sell_cell = (
        f"패밀리 {snap['sell_family_count']}개 / 시그널 {snap['sell_matched_count']}개"
        if res.sell_active
        else "- (매도 범위 밖)"
    )

    combo_parts = []
    for m in snap["buy_matched"]:
        combo_parts.append(f"[매수] {_esc(m['name'])}")
    for m in snap["sell_matched"]:
        combo_parts.append(f"[매도] {_esc(m['name'])}")
    combo_cell = "<br>".join(combo_parts) or "-"

    note_parts = [_esc(m["note"]) for m in snap["matched"] if m["note"]]
    key_cell = "<br>".join(note_parts) or "-"

    stat_parts = [f"{_esc(m['name'])}: {_esc(_stat_text(res, m['id'], m['direction']))}" for m in snap["matched"]]
    stat_cell = "<br>".join(stat_parts) or "-"

    tags = []
    if snap["family_count"] >= 2:
        tags.append(_tag("복합 시그널", "#1d4ed8"))
    elif snap["family_count"] == 1:
        tags.append(_tag("단독 시그널", "#475467"))
    if snap["sell_family_count"] > 0:
        tags.append(_tag("매도 신호", "#b42318"))
    if res.stale:
        tags.append(_tag("데이터 지연", "#b54708"))
    if t.held and t.entry_price is None:
        tags.append(_tag("진입가 미입력", "#b54708"))
    if snap["matched_count"] == 0 and snap["sell_matched_count"] == 0:
        tags.append(_tag("포착 없음", "#98a2b3"))
    tag_cell = "".join(tags) or "-"

    price_cell = _price(res.last_close, res.currency)
    as_of_cell = res.as_of.isoformat()

    cells = [name_cell, held_cell, as_of_cell, price_cell, buy_cell, sell_cell, combo_cell, key_cell, stat_cell, tag_cell]
    return "<tr>" + "".join(f'<td style="{S_TD}">{c}</td>' for c in cells) + "</tr>"


def build_html(
    results: list[TickerResult],
    failures: list[tuple[str, str]],
    run_date: date,
    profile: Profile | str,
    generated_at: str,
) -> str:
    profile_name = profile.name if isinstance(profile, Profile) else str(profile)
    matched_buy = sum(1 for r in results if r.snapshot["matched_count"] > 0)
    matched_sell = sum(1 for r in results if r.snapshot["sell_matched_count"] > 0)
    stale_count = sum(1 for r in results if r.stale)

    summary_lines = [
        f"기준 시각: {_esc(generated_at)} · 기준일: {_esc(run_date.isoformat())} · 프로파일: {_esc(profile_name)}",
        f"분석 종목 {len(results)}개 · 매수 포착 {matched_buy}개 · 매도 포착 {matched_sell}개 · 데이터 지연 {stale_count}개",
    ]
    if failures:
        fail_list = ", ".join(_esc(label) for label, _ in failures)
        summary_lines.append(f"<span style='color:#b42318;'>실패 종목 {len(failures)}개: {fail_list}</span>")

    header = "".join(
        f'<th style="{S_TH}">{h}</th>'
        for h in ["종목", "시장/보유", "기준일", "현재가", "매수 신호", "매도 신호", "포착 조합", "핵심 수치", "과거 통계", "상태"]
    )

    if results:
        body = "".join(_row_html(r) for r in sorted(results, key=_sort_key))
        table = f'<table role="presentation" style="{S_TABLE}"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>'
    else:
        table = (
            f'<table role="presentation" style="{S_TABLE}"><thead><tr>{header}</tr></thead>'
            f'<tbody><tr><td colspan="10" style="{S_TD}">분석된 종목이 없습니다.</td></tr></tbody></table>'
        )

    no_match = ""
    if results and matched_buy == 0 and matched_sell == 0:
        no_match = f"<p style='{S_SUMMARY}'>오늘은 포착된 시그널이 없습니다.</p>"

    return (
        "<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'></head>"
        f"<body style='{S_WRAP}'>"
        f"<h1 style='{S_TITLE}'>시그널 리포트 {run_date.isoformat()}</h1>"
        f"<p style='{S_SUMMARY}'>" + "<br>".join(summary_lines) + "</p>"
        f"{no_match}{table}"
        f"<p style='{S_FOOT}'>{_esc(DISCLAIMER)}</p>"
        "</body></html>"
    )


def build_text(results: list[TickerResult], run_date: date) -> str:
    """HTML을 표시하지 못하는 클라이언트를 위한 간단한 텍스트 본문."""
    lines = [f"시그널 리포트 {run_date.isoformat()}", ""]
    for r in sorted(results, key=_sort_key):
        s = r.snapshot
        lines.append(
            f"- {r.ticker.name} ({r.ticker.ticker}) {r.ticker.market} | 매수 {s['family_count']}/{s['matched_count']}"
            + (f" | 매도 {s['sell_family_count']}/{s['sell_matched_count']}" if r.sell_active else "")
        )
    lines += ["", DISCLAIMER]
    return "\n".join(lines)


def build_subject(results: list[TickerResult], run_date: date) -> str:
    buy = sum(1 for r in results if r.snapshot["matched_count"] > 0)
    sell = sum(1 for r in results if r.snapshot["sell_matched_count"] > 0)
    return f"[시그널] {run_date:%Y-%m-%d} 매수 {buy}종목 · 매도 {sell}종목"


def write_preview(html_body: str, path: Path = PREVIEW_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html_body, encoding="utf-8")
    return path


def send_email(subject: str, html_body: str, text_body: str) -> None:
    """Gmail SMTP(465, SSL)로 발송합니다. 설정은 환경변수(.env 포함)에서 읽습니다."""
    load_env()
    user = os.environ.get("SMTP_USER", "").strip()
    password = os.environ.get("SMTP_APP_PASSWORD", "").strip()
    to_raw = os.environ.get("MAIL_TO", "").strip()
    if not user or not password or not to_raw:
        raise EmailError("SMTP_USER, SMTP_APP_PASSWORD, MAIL_TO 중 비어 있는 값이 있습니다 (.env 또는 환경변수 확인)")
    recipients = [a.strip() for a in to_raw.split(",") if a.strip()]

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = ", ".join(recipients)
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    try:
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=30) as smtp:
            smtp.login(user, password)
            smtp.send_message(msg, from_addr=user, to_addrs=recipients)
    except (smtplib.SMTPException, OSError) as exc:
        raise EmailError(f"메일 발송 실패: {type(exc).__name__}: {exc}") from exc
    logger.info("메일 발송 완료: 수신자 %d명", len(recipients))
