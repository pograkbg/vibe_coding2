"""웹 앱 (Streamlit + Plotly). 로컬 실행 전용.

탭
- 차트: 종목별 캔들 차트, 시그널 마커, 중복 강조, 발생 이력, 사후 통계
  - 차트 표시 기간: 차트와 발생 이력에 보이는 구간
  - 통계 기간: 사후 수익률 통계를 계산하는 구간
- 관심종목 관리: 종목 추가(시세 검증 후 저장), 목록 편집·삭제·활성화

실행:
    python -m streamlit run src/chart_app.py
"""

from __future__ import annotations

import html
import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analyst import fetch_analyst_raw, normalize_analyst, yahoo_symbol
from src.collectors import fetch_ohlcv
from src.collectors.base import DataError
from src.config import CONFIG_DIR, ConfigError, Ticker, load_signal_settings, load_watchlist
from src.market_overview import (
    INDICATORS,
    build_overview,
    fetch_overview,
    indicator_tile_html,
    quote_from_closes,
)
from src.news import fetch_news, format_ago, translate_titles
from src.stock_search import fetch_kr_listing, fetch_us_listing, search_kr, search_us
from src.pipeline import analyze_ticker
from src.signals.price import rsi
from src.signals.aggregate import MAX_WINDOW, MIN_WINDOW, confluence
from src.signals.base import REGISTRY
from src.watchlist_store import WATCHLIST_PATH, add_ticker, list_tickers, make_ticker, save_edits

ROOT = Path(__file__).resolve().parents[1]
DISCLAIMER = "본 화면은 기술적 분석 참고 자료이며 투자 권유가 아닙니다. 과거 통계는 미래 수익을 보장하지 않습니다."
MARKER_COLORS = ["#e4572e", "#17bebb", "#76b041", "#ffc914", "#6a4c93", "#f15bb5", "#00bbf9"]
MARKET_LABEL = {"US": "미국", "KR": "국내"}
DATA_START = date(1990, 1, 1)  # 전체 기간 조회를 위해 가능한 한 길게 받습니다 (캐시됨)
MARKET_GROUPS = list(dict.fromkeys(group for group, _, _, _ in INDICATORS))  # 시장 개요 그룹 순서
FRAME_HEIGHT = 520  # 관심종목 목록 프레임 높이(px)
CHART_HEIGHT = 640  # 차트 높이(px) — 상단에서 크게 보이도록 키움

# 기간 라벨 -> 일수 (None이면 전체)
PERIODS: dict[str, int | None] = {"3개월": 92, "6개월": 183, "1년": 365, "2년": 730, "5년": 1825, "전체": None}
DEFAULT_DISPLAY = "1년"
DEFAULT_STATS = "전체"


@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(market: str, code: str) -> pd.DataFrame:
    """시세 조회. 캐시 키를 단순 타입으로 두기 위해 Ticker 대신 값을 받습니다."""
    end = date.fromordinal(date.today().toordinal() + 1)
    return fetch_ohlcv(Ticker(ticker=code, market=market, name=code), DATA_START, end)


@st.cache_data(ttl=3600, show_spinner=False)
def load_tickers() -> list[dict]:
    """활성 종목만 반환 (차트 탭용)."""
    return [
        {
            "ticker": t.ticker,
            "market": t.market,
            "asset_type": t.asset_type,
            "name": t.name,
            "target_price": t.target_price,
            "overrides": t.overrides,
        }
        for t in load_watchlist(WATCHLIST_PATH)
    ]


@st.cache_data(ttl=300, show_spinner=False)
def load_market_quotes() -> dict:
    """상단 시장 지표 시세 (5분 캐시). 항목별 실패는 None으로 들어옵니다. 조회 시각을 함께 저장합니다."""
    return {"quotes": fetch_overview(), "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M")}


@st.cache_data(ttl=900, show_spinner=False)
def load_analyst(market: str, code: str) -> dict:
    """애널리스트 원본 데이터 (15분 캐시). 현재가와의 결합은 화면에서 합니다."""
    return fetch_analyst_raw(yahoo_symbol(market, code))


def _universe_caption() -> str:
    """지수 구성 종목 기준일을 화면에 표시합니다 (갱신 스크립트가 남긴 current.json을 읽음)."""
    path = ROOT / "data" / "universe" / "current.json"
    try:
        cur = json.loads(path.read_text(encoding="utf-8"))
        return f"[유니버스 기준: S&P 500 {cur['sp500_종목수']}개 · 나스닥 100 {cur['ndx100_종목수']}개 · {cur['기준일']} 갱신]"
    except (OSError, ValueError, KeyError):
        return "[유니버스 기준: 갱신 기록 없음]"


def _news_index_symbol(market: str) -> str:
    """뉴스에 함께 보여 줄 시장 지수: 국내는 코스피, 미국은 S&P500 ETF."""
    return "^KS11" if market == "KR" else "SPY"


def render_market_bar() -> None:
    """상단 시장 개요 (얇은 띠): 기준 시점과 조회 시각을 함께 표시합니다."""
    cached = load_market_quotes()
    quotes = cached["quotes"]
    dates = [q["as_of"] for q in quotes.values() if q]
    as_of = max(dates).isoformat() if dates else "확인 불가"
    st.markdown(
        f"**시장 개요** · 기준일 **{as_of}** · 조회 {cached['fetched_at']} · "
        "Yahoo Finance 기준, 지연될 수 있는 참고 자료"
    )
    # 타일 띠: 지표 하나가 칸 하나 (이름 · 현재값 · 등락폭과 등락률)
    # 그룹별로 묶어서 표시: 그룹 이름 아래에 해당 지표 타일
    groups_html = []
    for group, rows in build_overview(quotes).items():
        tiles = "".join(indicator_tile_html(row) for row in rows)
        groups_html.append(
            f"<div class='mk-group' style='flex-grow:{len(rows)}'><div class='mk-gname'>{html.escape(group)}</div>"
            f"<div class='mk-strip'>{tiles}</div></div>"
        )
    st.markdown(
        "<style>.mk-wrap{display:flex;flex-wrap:nowrap;overflow-x:auto;align-items:stretch}"
        ".mk-group{display:flex;flex-direction:column;flex:1 1 0;min-width:0;padding:0 6px;border-left:1px solid var(--line,#e4e7ec)}"
        ".mk-group:first-child{border-left:0;padding-left:0}"
        ".mk-gname{font-size:15px;font-weight:700;color:var(--muted,#667085);margin-bottom:3px;white-space:nowrap}"
        ".mk-strip{display:flex;gap:0;flex:1}"
        ".mk-tile{flex:1 1 0;min-width:0;padding:2px 6px;border-right:1px solid var(--line,#e4e7ec)}"
        ".mk-tile:last-child{border-right:0}"
        ".mk-name{font-size:14px;color:var(--muted,#667085);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
        ".mk-val{font-size:19px;font-weight:700;font-variant-numeric:tabular-nums;color:var(--fg,#101828);white-space:nowrap}"
        ".mk-chg{font-size:14px;font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap}</style>"
        f"<div class='mk-wrap'>{''.join(groups_html)}</div>",
        unsafe_allow_html=True,
    )


# 시그널별 기준(매수 범위) 설명: 화면 표시용 문장
CRITERIA = {
    "RSI_REBOUND": "RSI 30 아래에서 30 위로 복귀",
    "MACD_BULL_CROSS": "MACD가 시그널선을 위로 돌파",
    "MA_GOLDEN_CROSS": "20일선이 60일선을 위로 돌파",
    "MA_PULLBACK_SUPPORT": "20일선 ±1% 지지 후 종가가 20일선 위",
    "BREAKOUT_20D": "직전 20일 고가 돌파",
    "VOLUME_SPIKE": "거래량 20일 평균의 2배 이상 + 상승 마감",
    "TARGET_PRICE_HIT": "설정한 목표 매수가 이하",
    "SELL_STOP_LOSS": "진입가 대비 -8% 이하 (손절)",
    "SELL_TRAILING_STOP": "최근 고점 대비 ATR 2배 이상 하락",
    "SELL_MA_BREAKDOWN": "20일선 아래 2봉 연속 마감",
    "SELL_MACD_BEAR_CROSS": "MACD가 시그널선을 아래로 돌파",
    "SELL_TARGET_REACHED": "설정한 목표 청산가 이상",
}


def render_side_panel(ticker: Ticker, df: pd.DataFrame, settings: dict, direction: str = "buy") -> None:
    """우측 패널 (시그널 통계): 현재 상태 요약, 시그널별 과거 통계, 애널리스트 참고 정보.

    종합 점수는 쓰지 않습니다 (가중치의 예측력이 검증되지 않았습니다).
    """
    # 통계는 설정된 전체 시그널 기준 (매도 포함, 보유 여부와 무관하게 계산)
    full = analyze_ticker(ticker, df, settings, window=1, sell_scope="all")
    price = float(df["close"].iloc[-1])

    # 1) 애널리스트 (참고) — 맨 위
    st.markdown("**애널리스트 (Yahoo Finance, 참고)**")
    raw = load_analyst(ticker.market, ticker.ticker)
    analyst = normalize_analyst(raw.get("targets"), raw.get("recs"), price)
    if analyst is None:
        st.write("데이터 없음 (국내 종목 또는 Yahoo에 등록된 의견이 없습니다)")
    else:
        m = analyst
        a1, a2 = st.columns(2)
        a1.metric("평균 목표가", f"{m['target_mean']:,.2f}" if m["target_mean"] else "-")
        a2.metric("상승 여력", f"{m['upside_pct']:+.1f}%" if m["upside_pct"] is not None else "-")
        if m["counts"]:
            c = m["counts"]
            st.write(
                f"의견 {m['total']}개: 강매수 {c['strongBuy']} · 매수 {c['buy']} · 보유 {c['hold']} · "
                f"매도 {c['sell']} · 강매도 {c['strongSell']}"
            )
        if m["target_high"] and m["target_low"]:
            st.write(f"목표가 범위: {m['target_low']:,.2f} ~ {m['target_high']:,.2f}")

    # 2) 시그널별 과거 통계 + 현재 근거 (시그널 · 방향 · 승률 · 현재 수치 · 기준)
    st.markdown("**시그널별 과거 통계와 현재 근거**")
    horizon = full.horizons[-1]
    stats = full.stats[full.stats["horizon_days"] == horizon].copy()
    stats = stats[(stats["n"] > 0) & (stats["direction"] == direction)]
    if stats.empty:
        st.write("과거 발생 이력이 없습니다.")
    else:
        rows = []
        for _, r in stats.iterrows():
            sid = r["signal_id"]
            res_sig = full.signal_results.get(sid)
            current = str(res_sig["note"].iloc[-1]) if res_sig is not None and len(res_sig) else "-"
            rows.append({
                "시그널": REGISTRY[sid].name,
                "방향": "매수" if r["direction"] == "buy" else "매도",
                "승률(%)": round(float(r["win_rate_pct"]), 1),
                "현재 수치": current or "-",
                "기준(매수 범위)": CRITERIA.get(sid, "-"),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(
        f"승률은 {horizon}거래일 뒤 상승 비율입니다. 승률이 50%를 넘어도 시장 평균보다 나은 것은 아닙니다. "
        "과거 통계는 미래 수익을 보장하지 않습니다."
    )


@st.cache_data(ttl=86400, show_spinner=False)
def load_kr_listing() -> pd.DataFrame:
    """국내 상장법인 목록 (하루 캐시)."""
    return fetch_kr_listing()


@st.cache_data(ttl=86400, show_spinner=False)
def load_us_listing() -> pd.DataFrame:
    """미국 상장 종목 목록 (하루 캐시)."""
    return fetch_us_listing()


@st.cache_data(ttl=900, show_spinner=False)
def translate_titles_cached(titles: tuple[str, ...]) -> tuple[str, ...]:
    """뉴스 제목 묶음 번역 (15분 캐시). 같은 목록이면 다시 번역하지 않습니다."""
    return tuple(translate_titles(list(titles)))


@st.cache_data(ttl=600, show_spinner=False)
def load_news(symbols: tuple[str, ...]) -> list[dict]:
    """종목 뉴스와 시장 지수 뉴스 (10분 캐시)."""
    return fetch_news(list(symbols))


def _safe_link(url: str | None) -> str:
    """http(s) 링크만 허용합니다. 그 밖의 주소는 링크를 걸지 않습니다."""
    return html.escape(url) if url and url.startswith(("http://", "https://")) else ""


def render_news(ticker: Ticker) -> None:
    """주요 뉴스: 카드형 그리드. 제목을 누르면 원문으로 이동합니다."""
    symbols = (yahoo_symbol(ticker.market, ticker.ticker),)  # 선택한 종목의 뉴스만
    items = load_news(symbols)
    with st.container(height=340, border=True):
        st.markdown("**주요 뉴스** · Yahoo Finance 기준")
        if not items:
            st.caption("표시할 뉴스가 없습니다.")
            return
        titles_ko = translate_titles_cached(tuple(n["title"] for n in items))
        cards = []
        for n, title_ko_raw in zip(items, titles_ko):
            title = html.escape(title_ko_raw)
            link = _safe_link(n["url"])
            publisher = html.escape(n["publisher"])
            ago = format_ago(n["published"])
            title_html = f"<a href='{link}' target='_blank' rel='noopener' class='nw-link'>{title}</a>" if link else title
            cards.append(
                "<div class='nw-card'>"
                f"<div class='nw-meta'><span class='nw-pub'>{publisher}</span><span>{ago}</span></div>"
                f"<div class='nw-title'>{title_html}</div>"
                "</div>"
            )
        style = (
            "<style>"
            ".nw-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:8px;}"
            ".nw-card{border:1px solid #e4e7ec;border-radius:10px;padding:10px 12px;background:#fff;}"
            ".nw-card:hover{border-color:#98a2b3;box-shadow:0 1px 4px rgba(16,24,40,.08);}"
            ".nw-meta{display:flex;justify-content:space-between;font-size:11px;color:#667085;margin-bottom:6px;}"
            ".nw-pub{font-weight:600;color:#344054;}"
            ".nw-title{font-size:13px;line-height:1.45;font-weight:600;color:#101828;"
            "display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;}"
            ".nw-link{color:inherit;text-decoration:none;}"
            ".nw-link:hover{text-decoration:underline;}"
            "</style>"
        )
        st.markdown(style + "<div class='nw-grid'>" + "".join(cards) + "</div>", unsafe_allow_html=True)


def _pick_ticker(name: str) -> None:
    """관심종목 버튼 클릭: 사이드바 종목 선택과 같은 값을 바꿉니다 (콜백에서만 세션 값을 바꿀 수 있음)."""
    st.session_state["ticker_choice"] = name


MARKET_SWITCH_CODE = {"국내": "KR", "국외 주식": "US_STOCK", "국외 ETF": "US_ETF"}


def watch_group(market: str, asset_type: str) -> str:
    """관심종목 그룹: 국내, 국외 주식, 국외 ETF."""
    if market == "KR":
        return "KR"
    return "US_ETF" if asset_type == "etf" else "US_STOCK"


def _switch_market(items: list[tuple[str, str]]) -> None:
    """스위치를 바꾸면 해당 그룹의 첫 종목으로 차트를 전환합니다."""
    code = MARKET_SWITCH_CODE[st.session_state["watch_market"]]
    firsts = [label for label, group in items if group == code]
    if firsts:
        st.session_state["ticker_choice"] = firsts[0]


def render_watchlist_buttons(items: list[tuple[str, str]], current: str, current_group: str) -> None:
    """관심종목 가로 메뉴바: 국내 / 국외 주식 / 국외 ETF 스위치 + 해당 그룹의 종목 버튼 줄."""
    options = list(MARKET_SWITCH_CODE)
    market_label = st.radio(
        "시장",
        options,
        index=list(MARKET_SWITCH_CODE.values()).index(current_group),
        horizontal=True,
        key="watch_market",
        label_visibility="collapsed",
        on_change=_switch_market,
        args=(items,),
    )
    code = MARKET_SWITCH_CODE[market_label]
    shown = [label for label, group in items if group == code]
    per_row = 10  # 한 줄에 10개씩
    for i in range(0, len(shown), per_row):
        chunk = shown[i:i + per_row]
        cols = st.columns(per_row)
        for col, label in zip(cols, chunk):
            col.button(
                label,
                key=f"pick_{label}",
                type="primary" if label == current else "secondary",
                use_container_width=True,
                on_click=_pick_ticker,
                args=(label,),
            )


def _slice(df: pd.DataFrame, days: int | None) -> pd.DataFrame:
    """마지막 봉 기준 최근 days일만 남깁니다. None이면 전체."""
    if days is None:
        return df
    return df[df.index >= df.index[-1] - pd.Timedelta(days=days)]


def _window_frame(results: dict[str, pd.DataFrame], window: int) -> pd.DataFrame:
    trig = pd.DataFrame({sid: r["triggered"].astype(bool) for sid, r in results.items()}).astype(int)
    return trig.rolling(window, min_periods=1).max().astype(bool)


def build_chart(
    df: pd.DataFrame,
    res,
    names: dict[str, str],
    families: dict[str, str],
    sel_ids: list[str],
    window: int,
    min_n: int,
    mode: str,
    display_days: int | None,
) -> go.Figure:
    view = _slice(df, display_days)
    # 2단 구성: 위는 가격·볼린저 밴드, 아래는 RSI (보조지표는 조건이 아니라 상태 표시용)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
    fig.add_trace(
        go.Candlestick(
            x=view.index,
            open=view["open"],
            high=view["high"],
            low=view["low"],
            close=view["close"],
            name="가격",
            increasing_line_color="#d62728",
            decreasing_line_color="#1f77b4",
        )
    )
    close = df["close"]
    fig.add_trace(go.Scatter(x=view.index, y=close.rolling(20).mean().loc[view.index], name="SMA20", line=dict(width=1)))
    fig.add_trace(go.Scatter(x=view.index, y=close.rolling(60).mean().loc[view.index], name="SMA60", line=dict(width=1)))
    mid20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    for series, label in ((mid20 + 2 * sd20, "볼린저 상단"), (mid20 - 2 * sd20, "볼린저 하단")):
        fig.add_trace(go.Scatter(x=view.index, y=series.loc[view.index], name=label,
                                 line=dict(width=1, dash="dot", color="#98a2b3")))
    rsi_series = rsi(close, 14)
    fig.add_trace(go.Scatter(x=view.index, y=rsi_series.loc[view.index], name="RSI(14)",
                             line=dict(width=1.5, color="#6a4c93")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#d62728", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#1f77b4", row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)

    if sel_ids:
        results = {sid: res.signal_results[sid] for sid in sel_ids}
        conf = confluence(results, families, window).loc[view.index]
        win = _window_frame(results, window).loc[view.index]

        metric = conf["family_count"] if mode == "패밀리" else conf["matched_count"]
        hit_dates = metric[metric >= min_n].index
        if len(hit_dates):
            hover = [
                f"{d.date()}<br>" + "<br>".join(names[s] for s in win.columns if win.loc[d, s])
                for d in hit_dates
            ]
            fig.add_trace(
                go.Scatter(
                    x=hit_dates,
                    y=view.loc[hit_dates, "high"] * 1.03,
                    mode="markers",
                    marker=dict(symbol="star", size=14, color="#ffb703", line=dict(width=1, color="#333")),
                    name=f"중복 {min_n}개 이상 ({mode})",
                    text=hover,
                    hovertemplate="%{text}<extra></extra>",
                )
            )

        for i, sid in enumerate(sel_ids):
            t = results[sid]["triggered"].loc[view.index]
            dates = t[t].index
            if len(dates) == 0:
                continue
            notes = results[sid]["note"].loc[dates]
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=view.loc[dates, "low"] * 0.97,
                    mode="markers",
                    marker=dict(symbol="circle", size=8, color=MARKER_COLORS[i % len(MARKER_COLORS)]),
                    name=names[sid],
                    text=notes.values,
                    hovertemplate=f"{names[sid]}<br>%{{x|%Y-%m-%d}}<br>%{{text}}<extra></extra>",
                )
            )

    fig.update_layout(
        height=620,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.08, x=0),
        hovermode="x unified",
    )
    return fig


def render_manage() -> None:
    st.subheader("종목 추가")
    st.caption("국내는 회사명 또는 종목코드로 검색해서 고르세요. 미국은 티커를 입력합니다. 추가 전에 시세를 한 번 확인합니다.")
    c1, c2 = st.columns([1, 3])
    market = c1.selectbox("시장", ["KR", "US"], format_func=lambda m: MARKET_LABEL[m], key="add_market")
    query = c2.text_input("종목명 또는 코드", placeholder="예: 제주반도체, 005930, AAPL", key="add_query")

    code, name = "", ""
    if query.strip():
        if market == "KR":
            hits = search_kr(query, load_kr_listing())
            label_of = lambda h: f"{h['name']} ({h['code']}) · {h['market']}"  # noqa: E731
        else:
            hits = search_us(query, load_us_listing())
            label_of = lambda h: f"{h['name']} ({h['code']}) · {h['market']}{' · ETF' if h.get('etf') else ''}"  # noqa: E731
        if not hits:
            st.info("검색 결과가 없습니다. 이름을 줄이거나 티커(예: NVDA)로 다시 입력해 보세요.")
        else:
            labels = [label_of(h) for h in hits]
            picked = st.selectbox("검색 결과에서 고르세요", labels, key=f"add_pick_{market}")
            hit = hits[labels.index(picked)]
            code, name = hit["code"], hit["name"]
            if market == "US":
                name = name.split(" / ")[-1] if " / " in name else name

    c3, c4 = st.columns(2)
    display_name = c3.text_input("표시 이름", value=name, key=f"add_name_{code}")
    target = c4.number_input("목표 매수가 (선택, 0이면 없음)", min_value=0.0, value=0.0, step=1.0, key="add_target")
    submitted = st.button("검증 후 추가", type="primary", disabled=not code)

    if submitted:
        try:
            candidate = make_ticker(market, code, display_name.strip() or name, target or None)
            with st.spinner(f"{candidate.ticker} 시세 확인 중..."):
                df = load_prices(candidate.market, candidate.ticker)
            add_ticker(WATCHLIST_PATH, candidate)
            load_tickers.clear()
            st.success(f"추가했습니다: {candidate.name} ({candidate.ticker}) · 최근 기준일 {df.index[-1].date()}")
        except DataError as exc:
            st.error(f"시세를 확인할 수 없어 추가하지 않았습니다: {exc}")
        except ValueError as exc:
            st.error(str(exc))
        except ConfigError as exc:
            st.error(f"설정 파일 오류: {exc}")

    st.subheader("등록 종목")
    try:
        all_tickers = list_tickers(WATCHLIST_PATH)
    except ConfigError as exc:
        st.error(f"설정 파일 오류: {exc}")
        return
    if not all_tickers:
        st.info("등록된 종목이 없습니다. 위에서 추가하세요.")
        return

    rows = [
        {
            "활성": t.enabled,
            "시장": t.market,
            "코드": t.ticker,
            "이름": t.name,
            "목표가": t.target_price,
            "삭제": False,
        }
        for t in all_tickers
    ]
    edited = st.data_editor(
        pd.DataFrame(rows),
        key="watchlist_editor",
        hide_index=True,
        num_rows="fixed",
        use_container_width=True,
        column_config={
            "활성": st.column_config.CheckboxColumn("활성", help="끄면 차트와 리포트에서 제외됩니다"),
            "시장": st.column_config.TextColumn("시장", disabled=True),
            "코드": st.column_config.TextColumn("코드", disabled=True),
            "이름": st.column_config.TextColumn("이름"),
            "목표가": st.column_config.NumberColumn("목표가", min_value=0.0, step=1.0, help="비우거나 0이면 없음"),
            "삭제": st.column_config.CheckboxColumn("삭제"),
        },
    )
    if st.button("변경사항 저장", type="primary"):
        keep = edited[~edited["삭제"].fillna(False).astype(bool)]
        payload = [
            {
                "market": r["시장"],
                "ticker": r["코드"],
                "name": r["이름"],
                "target_price": r["목표가"],
                "enabled": bool(r["활성"]),
            }
            for _, r in keep.iterrows()
        ]
        try:
            save_edits(WATCHLIST_PATH, payload)
            load_tickers.clear()
            removed = len(edited) - len(keep)
            st.success(f"저장했습니다. 삭제 {removed}건, 남은 종목 {len(keep)}건")
        except ValueError as exc:
            st.error(str(exc))


def render_chart() -> None:
    try:
        tickers = load_tickers()
    except ConfigError as exc:
        st.error(f"설정 오류: {exc}")
        return
    if not tickers:
        st.info("활성화된 관심 종목이 없습니다. '관심종목 관리' 탭에서 추가하세요.")
        return

    labels = {f"{t['name']} ({t['ticker']})": t for t in tickers}
    period_labels = list(PERIODS)
    # 종목은 관심종목 버튼(왼쪽)으로 고릅니다. 세션 값이 없거나 사라졌으면 첫 종목으로 시작합니다.
    if st.session_state.get("ticker_choice") not in labels:
        st.session_state["ticker_choice"] = next(iter(labels))
    choice = st.session_state["ticker_choice"]

    # 상단: 관심종목 메뉴바 (국내 / 국외 주식 / 국외 ETF)
    items = [(label, watch_group(t["market"], t.get("asset_type", "stock"))) for label, t in labels.items()]
    render_watchlist_buttons(items, choice, watch_group(labels[choice]["market"], labels[choice].get("asset_type", "stock")))

    # 차트 설정 값은 상단 우측 '설정' 메뉴에서 읽습니다
    display_label = st.session_state.get("display_label", DEFAULT_DISPLAY)
    window = st.session_state.get("window_days", 1)
    mode = "시그널"  # 중복은 발생한 시그널 개수로 셉니다 (패밀리 집계 개념은 화면에서 제외)

    display_days = PERIODS[display_label]

    t_cfg = labels[choice]
    ticker = Ticker(
        ticker=t_cfg["ticker"],
        market=t_cfg["market"],
        name=t_cfg["name"],
        target_price=t_cfg["target_price"],
        overrides=t_cfg["overrides"],
    )

    settings = load_signal_settings(CONFIG_DIR / "signals.json", REGISTRY)
    # 매도 시그널의 차트 표시는 3차 범위 (PRD v2 §8 FR-4). 1차에서는 매수 시그널만 노출
    direction = _direction()
    all_ids = [sid for sid in settings if REGISTRY[sid].direction == direction]
    default_ids = [sid for sid in all_ids if settings[sid].enabled]
    sel_ids = [s for s in st.session_state.get(f"sel_sigs_{direction}", default_ids) if s in all_ids]
    min_n = st.session_state.get(f"min_n_{direction}", min(2, max(len(sel_ids), 1)))

    try:
        df = load_prices(ticker.market, ticker.ticker)
    except DataError as exc:
        st.error(f"시세를 가져오지 못했습니다: {exc}")
        return

    for sid in settings:
        settings[sid].enabled = sid in sel_ids
    if not sel_ids:
        st.info("표시할 시그널을 1개 이상 선택하세요.")
        return
    try:
        res = analyze_ticker(ticker, df, settings, window=window, sell_scope="all")
    except DataError as exc:
        st.error(str(exc))
        return

    names = {sid: REGISTRY[sid].name for sid in REGISTRY}
    families = {sid: settings[sid].family for sid in sel_ids}

    st.divider()
    # 종목 헤더: 종목명, 현재가, 등락을 크게 보여 줍니다 (전문 주식 화면의 시세 헤더)
    price = df["close"].iloc[-1]
    price_txt = f"{price:,.2f}" if ticker.market == "US" else f"{price:,.0f}"
    q = quote_from_closes(df["close"])
    if q:
        up = q["change"] > 0
        down = q["change"] < 0
        chg_color = "#d62728" if up else "#1f77b4" if down else "#667085"
        chg_txt = f"{q['change']:+,.2f} ({q['change_pct']:+.2f}%)"
    else:
        chg_color, chg_txt = "#667085", ""
    status = "지연" if res.stale else "정상"
    st.markdown(
        f"<div class='px-head'><span class='px-name'>{html.escape(ticker.name)}</span>"
        f"<span class='px-price'>{price_txt}</span>"
        f"<span class='px-chg' style='color:{chg_color}'>{chg_txt}</span>"
        f"<span class='px-meta'>기준일 {df.index[-1].date()} · 중복 {res.snapshot['matched_count' if direction == 'buy' else 'sell_matched_count']}개 · "
        f"데이터 {status}</span></div>",
        unsafe_allow_html=True,
    )

    # 3열 구성: 왼쪽 관심종목, 가운데 차트, 오른쪽 분석 탭 (시그널 통계 · 뉴스)
    chart_col, side_col = st.columns([3.4, 1.9])
    with chart_col:
        fig = build_chart(df, res, names, families, sel_ids, window, int(min_n), mode, display_days)
        fig.update_layout(height=CHART_HEIGHT, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with side_col:
        tab_score, tab_news = st.tabs(["시그널 통계", "뉴스"])
        with tab_score:
            render_side_panel(ticker, df, load_signal_settings(CONFIG_DIR / "signals.json", REGISTRY), direction)
        with tab_news:
            render_news(ticker)

    st.divider()
    # 하단: 시그널 발생 이력 (사후 통계는 우측 '시그널 통계' 탭에서 확인)
    st.subheader(f"시그널 발생 이력 ({display_label})")
    with st.container():
        view_df = _slice(df, display_days)
        view_start = view_df.index[0]
        rows = []
        for sid in sel_ids:
            r = res.signal_results[sid]
            t = r["triggered"]
            for d in t[t & (t.index >= view_start)].index:
                rows.append({"날짜": d.date(), "시그널": names[sid], "패밀리": settings[sid].family, "근거": r["note"].loc[d]})
        if rows:
            hist = pd.DataFrame(rows).sort_values("날짜", ascending=False)
            st.dataframe(hist, use_container_width=True, hide_index=True)
        else:
            st.write("표시 기간에 발생한 시그널이 없습니다.")


CSS = """
<style>
.block-container {padding-top: 4rem; padding-bottom: 1rem; max-width: 1600px;}
h3 {margin: 0 !important; padding: 0 !important;}
div[data-testid="stVerticalBlock"] {gap: 0.5rem;}
.px-head {display:flex; flex-wrap:wrap; align-items:baseline; gap:12px; padding:6px 2px 10px 2px;
          border-bottom:1px solid #e4e7ec; margin-bottom:8px;}
.px-name {font-size:20px; font-weight:800; color:#101828;}
.px-price {font-size:26px; font-weight:800; color:#101828; font-variant-numeric: tabular-nums;}
.px-chg {font-size:15px; font-weight:700; font-variant-numeric: tabular-nums;}
.px-meta {font-size:12px; color:#667085; margin-left:auto;}
button[data-baseweb="tab"] {font-weight:600;}
</style>
"""


@st.dialog("관심종목 관리", width="large")
def manage_dialog() -> None:
    """관심종목 관리는 팝업으로 엽니다 (탭 대신 우측 상단 버튼)."""
    render_manage()


def _direction() -> str:
    """현재 방향: 'buy' 또는 'sell' (상단 토글)."""
    return "sell" if st.session_state.get("sig_dir") == "매도" else "buy"


def render_header() -> None:
    title_col, dir_col, settings_col, refresh_col, manage_col = st.columns([4.2, 2.2, 1.2, 1.2, 1.6])
    with title_col:
        st.markdown("### 시그널 뷰어")
    with dir_col:
        # 토글: 매수 시그널 / 매도 시그널 (차트 마커, 통계, 현재 근거가 함께 바뀜)
        st.segmented_control("방향", ["매수", "매도"], default="매수", key="sig_dir", label_visibility="collapsed")
    with settings_col:
        with st.popover("설정", use_container_width=True):
            st.selectbox("차트 기간", list(PERIODS), index=list(PERIODS).index(DEFAULT_DISPLAY), key="display_label")
            st.slider("중복 판정 (거래일)", MIN_WINDOW, MAX_WINDOW, 1, key="window_days")
            d = _direction()
            s_all = load_signal_settings(CONFIG_DIR / "signals.json", REGISTRY)
            opts = [sid for sid in s_all if REGISTRY[sid].direction == d]
            dflt = [sid for sid in opts if s_all[sid].enabled]
            st.multiselect("표시할 시그널", opts, default=dflt, format_func=lambda s: REGISTRY[s].name, key=f"sel_sigs_{d}")
            n = max(len(st.session_state.get(f"sel_sigs_{d}", dflt)), 1)
            st.number_input("중복 강조 기준 (최소 개수)", min_value=1, max_value=n, value=min(2, n), key=f"min_n_{d}")
    with refresh_col:
        if st.button("새로고침", use_container_width=True):
            st.cache_data.clear()  # 시세, 지표, 뉴스 캐시를 모두 비우고 다시 가져옵니다
            st.rerun()
    with manage_col:
        if st.button("관심종목 관리", use_container_width=True):
            manage_dialog()


def render_screening() -> None:
    """스크리닝 탭: 핵심 가설(종가 > 200일선 + 거래량 마름)에 해당하는 종목과 규칙 기반 의견.

    의견은 RSI(30 이하 가점), 볼린저 위치(하단 근처 가점), MACD 상태를 합산한 참고 규칙입니다.
    검증되지 않은 규칙이므로 추천이 아니라 확인용입니다.
    """
    path = ROOT / "reports" / "screener_core.csv"
    st.markdown("**스크리닝 · 핵심 가설: 종가 > 200일선 + 거래량 마름**")
    st.caption(
        "의견 기준(점수 합계): RSI 30 이하 +2 · 볼린저 하단 근처(%B 20 이하) +2 · "
        "MACD 상향 돌파(오늘) +2, 위에서 상승 +1, 아래에서 회복 +1. "
        "합계 4 이상 Strong buy, 2~3 Buy, 그 외 Hold. 검증되지 않은 참고 규칙입니다."
    )
    if not path.exists():
        st.info("스크리닝 결과가 없습니다. 터미널에서 `python scripts/screen_core.py`를 실행하세요.")
        return
    res = pd.read_csv(path, encoding="utf-8-sig")
    base = res["유니버스 기준일"].iloc[0] if len(res) and "유니버스 기준일" in res.columns else "-"
    st.write(f"유니버스 기준일 {base} · 해당 종목 {len(res)}개")
    cols = [c for c in ["종목", "종가", "RSI(14)", "볼린저 위치(%B)", "MACD", "시그널선", "MACD 상태", "의견", "점수"] if c in res.columns]
    st.dataframe(
        res[cols],
        hide_index=True,
        use_container_width=True,
        height=520,
        column_config={
            "종목": st.column_config.TextColumn("종목", width="small"),
            "종가": st.column_config.NumberColumn("종가", format="%.2f", width="small"),
            "RSI(14)": st.column_config.NumberColumn("RSI · 30 이하 매수", format="%.1f", width="small"),
            "볼린저 위치(%B)": st.column_config.NumberColumn("볼린저 %B · 20 이하 매수", format="%.1f", width="small"),
            "MACD": st.column_config.NumberColumn("MACD 값", format="%.2f", width="small"),
            "시그널선": st.column_config.NumberColumn("시그널선 값", format="%.2f", width="small"),
            "MACD 상태": st.column_config.TextColumn("MACD · 상향 돌파 매수", width="large"),
            "의견": st.column_config.TextColumn("의견 · 합계 4↑ Strong buy / 2↑ Buy", width="medium"),
            "점수": st.column_config.NumberColumn("점수", format="%d", width="small"),
        },
    )


def main() -> None:
    st.set_page_config(page_title="시그널 뷰어", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    render_header()
    st.caption(DISCLAIMER + " " + _universe_caption())
    render_market_bar()
    st.divider()
    tab_chart, tab_screen = st.tabs(["차트", "스크리닝"])
    with tab_chart:
        render_chart()
    with tab_screen:
        render_screening()


main()
