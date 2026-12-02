"""MVP 실행 진입점 (CLI).

사용 예:
    python -m src.run_daily
    python -m src.run_daily --profile mid
    python -m src.run_daily --window 3
    python -m src.run_daily --signals RSI_REBOUND,VOLUME_SPIKE
    python -m src.run_daily --only 005930 --no-cache
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from src.collectors import fetch_ohlcv
from src.collectors.base import DataError
from src.config import (
    CONFIG_DIR,
    LOG_DIR,
    REPORT_DIR,
    ConfigError,
    load_signal_settings,
    load_watchlist,
)
from src.email_report import (
    EmailError,
    build_html,
    build_subject,
    build_text,
    send_email,
    should_send,
    write_preview,
)
from src.pipeline import TickerResult, analyze_ticker
from src.settings_loader import get_profile, load_profiles, load_settings
from src.signals.aggregate import MAX_WINDOW, MIN_WINDOW
from src.signals.base import REGISTRY

logger = logging.getLogger("signal_monitor")

DISCLAIMER = (
    "본 결과는 기술적 분석 참고 자료이며 투자 권유가 아닙니다. 과거 통계는 미래 수익을 보장하지 않습니다. "
    "매도 시그널은 청산 조건 충족 알림이며 실제 매매 판단은 사용자 책임입니다."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="매수·매도 시그널 MVP 실행")
    p.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    p.add_argument("--profile", type=str, default="", help="투자 기간 프로파일 (short | mid). 생략 시 settings.json 값")
    p.add_argument(
        "--window",
        type=int,
        default=None,
        help=f"중복 판정 윈도우(거래일), {MIN_WINDOW}~{MAX_WINDOW}. 생략 시 프로파일 기본값",
    )
    p.add_argument("--signals", type=str, default="", help="쉼표로 구분한 시그널 ID (생략 시 설정값 사용)")
    p.add_argument("--only", type=str, default="", help="특정 종목 코드만 실행 (쉼표 구분)")
    p.add_argument("--lookback-years", type=int, default=4, help="사후 통계용 과거 데이터 기간")
    p.add_argument("--sleep", type=float, default=None, help="종목 간 호출 간격(초). 생략 시 settings.json 값")
    p.add_argument("--no-cache", action="store_true", help="캐시를 무시하고 다시 수집")
    p.add_argument("--preview", action="store_true", help="HTML 리포트를 reports/preview.html로 저장 (발송 안 함)")
    p.add_argument("--email", action="store_true", help="HTML 리포트를 Gmail로 발송 (.env 설정 필요)")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)
    if args.window is not None and not MIN_WINDOW <= args.window <= MAX_WINDOW:
        p.error(f"--window는 {MIN_WINDOW}~{MAX_WINDOW} 사이여야 합니다")
    return args


def setup_logging(debug: bool) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if debug else logging.INFO
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = logging.FileHandler(LOG_DIR / f"run_{datetime.now():%Y%m%d}.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(fmt)
    root = logging.getLogger("signal_monitor")
    root.setLevel(level)
    root.handlers = [file_handler, stream]
    logging.getLogger("src").setLevel(level)
    logging.getLogger("src").handlers = [file_handler, stream]


def _split(csv: str) -> set[str]:
    return {s.strip() for s in csv.split(",") if s.strip()}


def run(args: argparse.Namespace, today: date | None = None) -> tuple[list[TickerResult], list[tuple[str, str]]]:
    today = today or date.today()
    start = today - timedelta(days=365 * args.lookback_years)
    end = today + timedelta(days=1)  # 종료일 미포함 API 대응

    app = load_settings(args.config_dir / "settings.json")
    profiles = load_profiles(args.config_dir / "profiles.json")
    profile = get_profile(args.profile or app.horizon_profile, profiles)
    request_interval = app.request_interval_sec if args.sleep is None else args.sleep

    tickers = load_watchlist(args.config_dir / "watchlist.json")
    tickers = [t for t in tickers if t.market in app.markets]  # 시장 선택 (PRD v2 §5.3)
    if args.only:
        wanted_tickers = _split(args.only)
        tickers = [t for t in tickers if t.ticker in wanted_tickers]
    if not tickers:
        raise ConfigError("실행할 종목이 없습니다 (watchlist.json과 settings.json의 markets 확인)")

    settings = load_signal_settings(args.config_dir / "signals.json", REGISTRY)
    if args.signals:
        wanted_signals = _split(args.signals)
        unknown = wanted_signals - set(REGISTRY)
        if unknown:
            raise ConfigError(f"알 수 없는 시그널 ID: {sorted(unknown)}")
        for sid, st in settings.items():
            st.enabled = sid in wanted_signals

    logger.info("프로파일=%s 봉=%s 시장=%s 매도범위=%s", profile.name, profile.bar, ",".join(app.markets), app.sell_scope)

    results: list[TickerResult] = []
    failures: list[tuple[str, str]] = []
    for i, ticker in enumerate(tickers):
        label = f"{ticker.market} {ticker.ticker}"
        try:
            df = fetch_ohlcv(ticker, start, end, use_cache=not args.no_cache)
            results.append(
                analyze_ticker(
                    ticker,
                    df,
                    settings,
                    window=args.window,
                    profile=profile,
                    sell_scope=app.sell_scope,
                    round_trip_cost_pct=app.round_trip_cost_pct,
                )
            )
            logger.info("완료: %s (%s)", label, ticker.name)
        except (DataError, ValueError, KeyError) as exc:
            logger.error("실패: %s - %s", label, exc)
            failures.append((label, str(exc)))
        except Exception as exc:  # 종목 단위 격리: 예상치 못한 오류도 전체를 멈추지 않음
            logger.exception("예상치 못한 오류: %s", label)
            failures.append((label, f"{type(exc).__name__}: {exc}"))
        if i < len(tickers) - 1 and request_interval > 0:
            time.sleep(request_interval)
    return results, failures


def _fmt_price(value: float, currency: str) -> str:
    return f"${value:,.2f}" if currency == "USD" else f"₩{value:,.0f}"


def _stat_lookup(res: TickerResult, sid: str, horizon: int, direction: str) -> str:
    row = res.stats[(res.stats["signal_id"] == sid) & (res.stats["horizon_days"] == horizon)]
    if row.empty:
        return "-"
    r = row.iloc[0]
    if r["n"] == 0:
        return "발생 없음"
    tag = " (표본 부족)" if r["small_sample"] else ""
    label = "회피" if direction == "sell" else "초과"  # excess_pct는 매도일 때 이미 부호가 뒤집혀 있음
    hold = "홀드아웃 ✔" if r["holdout_ok"] else "홀드아웃 ✘"
    return (
        f"승률 {r['win_rate_pct']:.0f}% / 평균 {r['mean_pct']:+.2f}% / {label} {r['excess_pct']:+.2f}%p "
        f"(n={int(r['n'])}, {hold}){tag}"
    )


def format_report(results: list[TickerResult], failures: list[tuple[str, str]], window: int | None = None) -> str:
    lines: list[str] = []
    profile = results[0].profile if results else "-"
    win_label = f"{window}거래일" if window is not None else "프로파일 기본값"
    lines.append(f"시그널 리포트 | 실행 {datetime.now():%Y-%m-%d %H:%M} | 프로파일 {profile} | 윈도우 {win_label}")
    lines.append("")

    ordered = sorted(
        results,
        key=lambda r: (
            -r.snapshot["sell_family_count"] if r.sell_active else 0,
            -r.snapshot["family_count"],
            -r.snapshot["matched_count"],
            r.ticker.name,
        ),
    )
    rows = []
    for r in ordered:
        snap = r.snapshot
        buy_names = " + ".join(m["name"] for m in snap["buy_matched"]) or "-"
        sell_names = " + ".join(m["name"] for m in snap["sell_matched"]) or "-"
        tags = []
        if snap["matched_count"] == 0 and snap["sell_matched_count"] == 0:
            tags.append("포착 없음")
        if r.stale:
            tags.append("데이터 지연")
        if r.ticker.held and r.ticker.entry_price is None:
            tags.append("진입가 미입력")
        rows.append(
            {
                "종목": f"{r.ticker.name} ({r.ticker.ticker})",
                "시장": r.ticker.market,
                "보유": "보유" if r.ticker.held else "미보유",
                "기준일": r.as_of.isoformat(),
                "현재가": _fmt_price(r.last_close, r.currency),
                "매수 패밀리": snap["family_count"],
                "매수 시그널": buy_names,
                "매도 패밀리": snap["sell_family_count"] if r.sell_active else "-",
                "매도 시그널": sell_names if r.sell_active else "(매도 범위 밖)",
                "비고": ", ".join(tags) or "-",
            }
        )
    if rows:
        lines.append(pd.DataFrame(rows).to_string(index=False))
    else:
        lines.append("분석된 종목이 없습니다.")

    details = [r for r in ordered if r.snapshot["matched"]]
    if details:
        horizon = details[0].horizons[-1]
        lines.append("")
        lines.append(f"[포착 상세] (사후 통계: 발생 후 {horizon}거래일 기준)")
        for r in details:
            lines.append(f"- {r.ticker.name} ({r.ticker.ticker})")
            for m in r.snapshot["matched"]:
                stat = _stat_lookup(r, m["id"], r.horizons[-1], m["direction"])
                tag = "매수" if m["direction"] == "buy" else "매도"
                lines.append(
                    f"    · [{tag}] {m['name']} [{m['family']}] {m['note']} @ {pd.Timestamp(m['date']).date()} | {stat}"
                )

    if failures:
        lines.append("")
        lines.append("[실패 종목]")
        for label, msg in failures:
            lines.append(f"- {label}: {msg}")

    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def write_reports(results: list[TickerResult], run_date: date, out_dir: Path = REPORT_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_rows = []
    stat_frames = []
    for r in results:
        s = r.snapshot
        snap_rows.append(
            {
                "ticker": r.ticker.ticker,
                "market": r.ticker.market,
                "name": r.ticker.name,
                "held": r.ticker.held,
                "profile": r.profile,
                "as_of": r.as_of.isoformat(),
                "last_close": r.last_close,
                "currency": r.currency,
                "matched_count": s["matched_count"],
                "family_count": s["family_count"],
                "sell_matched_count": s["sell_matched_count"] if r.sell_active else None,
                "sell_family_count": s["sell_family_count"] if r.sell_active else None,
                "matched_signals": ";".join(m["id"] for m in s["matched"]),
                "stale": r.stale,
            }
        )
        st = r.stats.copy()
        st.insert(0, "ticker", r.ticker.ticker)
        st.insert(1, "profile", r.profile)
        stat_frames.append(st)

    snap_path = out_dir / f"snapshot_{run_date:%Y%m%d}.csv"
    stats_path = out_dir / f"stats_{run_date:%Y%m%d}.csv"
    pd.DataFrame(snap_rows).to_csv(snap_path, index=False, encoding="utf-8-sig")
    stats_df = pd.concat(stat_frames, ignore_index=True) if stat_frames else pd.DataFrame()
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")
    return snap_path, stats_path


def main(argv: list[str] | None = None) -> int:
    # Windows 콘솔(cp949)에서도 ₩ 등 문자를 출력할 수 있도록 UTF-8로 전환
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    setup_logging(args.debug)
    try:
        results, failures = run(args)
    except ConfigError as exc:
        logger.error("설정 오류: %s", exc)
        return 1

    print(format_report(results, failures, args.window))
    if results:
        snap_path, stats_path = write_reports(results, date.today())
        print(f"\n저장: {snap_path}\n저장: {stats_path}")

    if args.preview or args.email:
        status = _deliver_email(args, results, failures)
        if status != 0:
            return status
    return 0 if results else 2


def _deliver_email(args: argparse.Namespace, results: list[TickerResult], failures: list[tuple[str, str]]) -> int:
    """HTML 리포트 생성 후 미리보기 저장 또는 발송 (PRD v2 FR-5)."""
    app = load_settings(args.config_dir / "settings.json")
    run_date = date.today()
    profile_name = results[0].profile if results else app.horizon_profile
    html_body = build_html(
        results,
        failures,
        run_date,
        profile_name,
        generated_at=f"{datetime.now():%Y-%m-%d %H:%M}",
    )

    if args.preview:
        path = write_preview(html_body)
        print(f"미리보기 저장: {path}")

    if args.email:
        if not should_send(results, app.report_send_policy):
            print(f"발송 정책({app.report_send_policy})에 따라 메일을 보내지 않습니다.")
            return 0
        try:
            send_email(build_subject(results, run_date), html_body, build_text(results, run_date))
        except EmailError as exc:
            logger.error("%s", exc)
            print(f"메일 발송 실패: {exc}")
            return 3
        print("메일 발송 완료")
    return 0


if __name__ == "__main__":
    sys.exit(main())
