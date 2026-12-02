"""이메일 HTML 리포트 테스트 (PRD v2 FR-5). 네트워크와 실제 발송은 하지 않습니다."""

from datetime import date

import pytest

from src.config import Ticker, load_signal_settings
from src.email_report import (
    DISCLAIMER,
    EmailError,
    build_html,
    build_subject,
    build_text,
    load_env,
    send_email,
    should_send,
    write_preview,
)
from src.pipeline import analyze_ticker
from src.settings_loader import DEFAULT_PROFILES
from src.signals.base import REGISTRY
from tests.helpers import flat_frame, make_ohlcv

RUN_DATE = date(2026, 12, 2)


def _settings():
    return load_signal_settings("none.json", REGISTRY)


def _result(name, ticker, held=False, entry=None, seed=3, sell_scope="held_only"):
    df = make_ohlcv(300, seed=seed)
    t = Ticker(
        ticker=ticker,
        market="US",
        name=name,
        held=held,
        entry_price=float(df["close"].iloc[100]) if entry else None,
        entry_date=str(df.index[100].date()) if entry else None,
    )
    return analyze_ticker(t, df, _settings(), window=3, profile=DEFAULT_PROFILES["short"], sell_scope=sell_scope)


def test_html_has_table_headers_inline_styles_and_disclaimer():
    results = [_result("Apple", "AAPL"), _result("SPY", "SPY", seed=8)]
    body = build_html(results, [], RUN_DATE, "short", "2026-12-02 07:30")
    assert "<table" in body
    for header in ["종목", "시장/보유", "기준일", "현재가", "매수 신호", "매도 신호", "포착 조합", "핵심 수치", "과거 통계", "상태"]:
        assert header in body
    assert "<style" not in body  # Gmail 호환: 인라인 CSS만 사용
    assert "style=" in body
    assert DISCLAIMER in body


def test_names_are_escaped():
    results = [_result("<script>x</script>", "AAPL")]
    body = build_html(results, [], RUN_DATE, "short", "t")
    assert "<script>x</script>" not in body
    assert "&lt;script&gt;" in body


def _flat_result(name, ticker, held=False, entry_price=None):
    """가격이 변하지 않는 데이터: 매수 시그널은 발생하지 않습니다 (포착 없음 확정)."""
    t = Ticker(ticker=ticker, market="US", name=name, held=held, entry_price=entry_price)
    return analyze_ticker(t, flat_frame(300, price=100.0), _settings(), window=3, profile=DEFAULT_PROFILES["short"])


def test_held_ticker_with_sell_signal_is_listed_first():
    free = _flat_result("Free", "SPY")
    # 진입가 150 대비 현재가 100 => 손절선(-8%) 이탈로 매도 시그널 확정
    held = _flat_result("Held", "AAPL", held=True, entry_price=150.0)
    assert held.snapshot["sell_family_count"] > 0
    body = build_html([free, held], [], RUN_DATE, "short", "t")
    assert body.index(">Held<") < body.index(">Free<")


def test_empty_results_show_message_and_failures_are_listed():
    body = build_html([], [("KR 000000", "데이터 없음")], RUN_DATE, "short", "t")
    assert "분석된 종목이 없습니다." in body
    assert "실패 종목 1개" in body
    assert "KR 000000" in body


def test_no_match_day_shows_summary_line():
    r = _flat_result("SPY", "SPY")
    assert r.snapshot["matched_count"] == 0 and r.snapshot["sell_matched_count"] == 0
    body = build_html([r], [], RUN_DATE, "short", "t")
    assert "포착된 시그널이 없습니다" in body


def test_send_policy_always_and_on_match():
    quiet = _flat_result("SPY", "SPY")
    assert should_send([quiet], "always") is True
    assert should_send([quiet], "on_match") is False
    alert = _flat_result("Held", "AAPL", held=True, entry_price=150.0)
    assert should_send([alert], "on_match") is True


def test_subject_and_text_body_summarize_counts():
    r = _flat_result("SPY", "SPY")
    subject = build_subject([r], RUN_DATE)
    assert subject.startswith("[시그널] 2026-12-02")
    text = build_text([r], RUN_DATE)
    assert "SPY" in text
    assert DISCLAIMER in text


def test_preview_file_is_written(tmp_path):
    path = write_preview("<html>미리보기</html>", tmp_path / "preview.html")
    assert path.read_text(encoding="utf-8") == "<html>미리보기</html>"


def test_send_without_credentials_raises(monkeypatch, tmp_path):
    for key in ("SMTP_USER", "SMTP_APP_PASSWORD", "MAIL_TO"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("src.email_report.ENV_PATH", tmp_path / "missing.env")

    def _no_network(*args, **kwargs):  # 테스트에서 실제 SMTP 연결이 일어나면 즉시 실패
        raise AssertionError("테스트 중 SMTP 연결을 시도했습니다")

    monkeypatch.setattr("src.email_report.smtplib.SMTP_SSL", _no_network)
    with pytest.raises(EmailError):
        send_email("제목", "<p>본문</p>", "본문")


def test_load_env_does_not_override_existing_values(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("MAIL_TO=from_file@example.com\nSMTP_USER=\"file_user@example.com\"\n", encoding="utf-8")
    monkeypatch.setenv("MAIL_TO", "from_env@example.com")
    monkeypatch.delenv("SMTP_USER", raising=False)
    load_env(env)
    import os

    assert os.environ["MAIL_TO"] == "from_env@example.com"
    assert os.environ["SMTP_USER"] == "file_user@example.com"
    monkeypatch.delenv("SMTP_USER", raising=False)
