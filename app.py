import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from requests.auth import HTTPBasicAuth

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="Parkes Stock Scanner", page_icon="📈", layout="wide")
st.title("📈 Parkes Stock Scanner")
st.caption("Preset: verified Trading 212 US shares · $1–$20 · minutes-to-hours setups · research only")

# Fixed starting strategy profile. These are defaults, not claims of optimal parameters.
PRESET = {
    "min_price": 1.0, "max_price": 20.0,
    "min_avg_daily_volume": 500_000,
    "min_relative_volume": 1.5,
    "min_latest_5m_volume": 10_000,
    "min_score": 55,
    "batch_size": 20,
}
ET = ZoneInfo("America/New_York")


def secret(k):
    try:
        return st.secrets.get(k, os.getenv(k, ""))
    except Exception:
        return os.getenv(k, "")


def alpaca_headers():
    key = secret("ALPACA_API_KEY")
    sec = secret("ALPACA_SECRET_KEY") or secret("ALPACA_API_SECRET")
    if not key or not sec:
        raise RuntimeError("Add ALPACA_API_KEY and ALPACA_SECRET_KEY in Streamlit Secrets.")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec}


def norm_t212(t):
    t = str(t).strip().upper()
    return t[:-6] if t.endswith("_US_EQ") else t


@st.cache_data(ttl=600, show_spinner=False)
def t212_instruments():
    key, sec = secret("TRADING212_API_KEY"), secret("TRADING212_API_SECRET")
    if not key or not sec:
        raise RuntimeError("Add Trading 212 read-only API credentials, or upload its instrument CSV.")
    url = "https://live.trading212.com/api/v0/equity/metadata/instruments"
    r = requests.get(url, auth=HTTPBasicAuth(key, sec), timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        return df
    return df[(df["type"] == "STOCK") & (df["currencyCode"] == "USD")].copy()


@st.cache_data(ttl=1800, show_spinner=False)
def alpaca_assets():
    url = "https://paper-api.alpaca.markets/v2/assets"
    r = requests.get(url, params={"status": "active", "asset_class": "us_equity"},
                     headers=alpaca_headers(), timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if not df.empty and "tradable" in df:
        df = df[df["tradable"] == True]
    return df


def verified_universe(csv_df=None):
    t = csv_df.copy() if csv_df is not None else t212_instruments()
    if t.empty:
        return pd.DataFrame()
    a = alpaca_assets()
    t["alpaca_symbol"] = t["ticker"].map(norm_t212)
    cols = ["symbol"] + (["name"] if "name" in a.columns else [])
    out = t.merge(a[cols], left_on="alpaca_symbol", right_on="symbol", how="inner")
    return out.drop_duplicates("ticker").reset_index(drop=True)


def fetch_bars(symbols, timeframe, start, end, limit=10000):
    """Fetch all pages; recursively isolate invalid symbols instead of losing a batch."""
    if not symbols:
        return {}
    params = {
        "symbols": ",".join(symbols), "timeframe": timeframe,
        "start": start.isoformat().replace("+00:00", "Z"),
        "end": end.isoformat().replace("+00:00", "Z"),
        "feed": "iex", "limit": limit, "sort": "asc", "adjustment": "split",
    }
    out = {}
    page_token = None
    while True:
        request_params = dict(params)
        if page_token:
            request_params["page_token"] = page_token
        r = requests.get("https://data.alpaca.markets/v2/stocks/bars", params=request_params,
                         headers=alpaca_headers(), timeout=45)
        if r.status_code == 400 and len(symbols) > 1:
            mid = len(symbols) // 2
            left = fetch_bars(symbols[:mid], timeframe, start, end, limit)
            right = fetch_bars(symbols[mid:], timeframe, start, end, limit)
            return {**left, **right}
        if r.status_code == 400:
            return {}
        if r.status_code == 429:
            raise RuntimeError("Alpaca rate limit reached. Wait before scanning another batch.")
        r.raise_for_status()
        payload = r.json()
        for symbol, bars in payload.get("bars", {}).items():
            out.setdefault(symbol, []).extend(bars)
        page_token = payload.get("next_page_token")
        if not page_token:
            break
    return out


def frame_for(payload, symbol):
    rows = payload.get(symbol, [])
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    d["time"] = pd.to_datetime(d["t"], utc=True)
    for c in ["o", "h", "l", "c", "v"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.dropna(subset=["c", "v"]).sort_values("time").drop_duplicates("time").reset_index(drop=True)


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def analyse_symbol(item, intraday_payload, daily_payload, now):
    symbol = item["alpaca_symbol"]
    d = frame_for(intraday_payload, symbol)
    daily = frame_for(daily_payload, symbol)
    if len(d) < 25:
        return None

    # Exclude the latest bar if it is still forming; avoid signals on a partial candle.
    d = d.iloc[:-1].copy() if len(d) > 1 else d
    if len(d) < 25:
        return None
    local_times = d.time.dt.tz_convert(ET)
    session_date = now.astimezone(ET).date()
    today_mask = local_times.dt.date == session_date
    today_bars = d[today_mask].copy()
    # VWAP and the session open should use regular US market hours where available.
    if not today_bars.empty:
        today_local = today_bars.time.dt.tz_convert(ET)
        regular_mask = (today_local.dt.strftime("%H:%M") >= "09:30") & (today_local.dt.strftime("%H:%M") <= "16:00")
        session = today_bars[regular_mask].copy()
    else:
        session = pd.DataFrame()
    if session.empty:
        session = today_bars.copy() if not today_bars.empty else d.copy()

    close = d.c.astype(float)
    high = d.h.astype(float)
    low = d.l.astype(float)
    vol = d.v.astype(float)
    price = float(close.iloc[-1])
    if price <= 0:
        return None

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    rsi14 = rsi(close, 14)
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()

    # Session VWAP based on typical price and traded volume.
    typical = (session.h + session.l + session.c) / 3
    cumulative_vol = session.v.cumsum().replace(0, np.nan)
    vwap = float((typical * session.v).sum() / session.v.sum()) if session.v.sum() else float("nan")

    # Current 5m volume relative to the preceding 20 completed 5m bars.
    prior_vol = vol.iloc[-21:-1]
    avg_5m_vol = float(prior_vol.mean()) if len(prior_vol) else 0
    rvol = float(vol.iloc[-1] / avg_5m_vol) if avg_5m_vol > 0 else 0

    # 20-session average daily volume (a real daily-bar liquidity check).
    daily = daily.sort_values("time")
    avg_daily_vol = float(daily.v.tail(20).mean()) if len(daily) >= 5 else 0
    today_open = float(session.o.iloc[0]) if len(session) else float(d.close.iloc[0])
    day_change = (price / today_open - 1) * 100 if today_open > 0 else 0

    # Opening range: first 15 minutes of regular US trading.
    session_local = session.time.dt.tz_convert(ET)
    regular = session[session_local.dt.time >= datetime.strptime("09:30", "%H:%M").time()]
    regular_local = regular.time.dt.tz_convert(ET) if not regular.empty else pd.Series(dtype=object)
    opening = regular[regular_local.dt.strftime("%H:%M") < "09:45"] if not regular.empty else regular
    opening_high = float(opening.h.max()) if not opening.empty else float("nan")
    prior_high = float(high.iloc[-21:-1].max()) if len(high) >= 21 else float(high.iloc[:-1].max())
    breakout = bool(price > prior_high and prior_high > 0)
    opening_break = bool(not np.isnan(opening_high) and price > opening_high)

    previous_close = close.shift(1)
    true_range = pd.concat([(high - low), (high - previous_close).abs(), (low - previous_close).abs()], axis=1).max(axis=1)
    atr = float(true_range.rolling(14).mean().iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        atr = price * 0.02
    rsi_now = float(rsi14.iloc[-1]) if np.isfinite(rsi14.iloc[-1]) else 50.0
    trend_up = bool(ema9.iloc[-1] > ema20.iloc[-1])
    above_vwap = bool(np.isfinite(vwap) and price > vwap)
    macd_up = bool(macd_line.iloc[-1] > macd_signal.iloc[-1])
    rising_volume = rvol >= 1.5
    higher_lows = bool(low.iloc[-1] > low.iloc[-4]) if len(low) >= 4 else False

    # Transparent weighted confluence score, not a trained probability.
    components = {
        "VWAP support": 18 if above_vwap else 0,
        "EMA 9/20 trend": 16 if trend_up else 0,
        "Relative volume": 18 if rising_volume else 0,
        "RSI momentum": 12 if 50 <= rsi_now <= 70 else (5 if 45 <= rsi_now < 50 else 0),
        "MACD confirmation": 10 if macd_up else 0,
        "Price breakout": 14 if breakout else (8 if opening_break else 0),
        "Higher lows": 7 if higher_lows else 0,
        "Positive session": 5 if day_change > 0 else 0,
    }
    score = int(sum(components.values()))

    # Signal tiers separate early watch from an actual multi-factor confirmation.
    confirmed = score >= 70 and above_vwap and trend_up and rising_volume and 50 <= rsi_now <= 70 and (breakout or opening_break)
    early_watch = score >= 55 and above_vwap and trend_up and (rising_volume or macd_up)
    if confirmed:
        signal = "BUY SETUP — confirmed"
    elif early_watch:
        signal = "WATCH — developing"
    elif price < vwap and not trend_up:
        signal = "AVOID / EXIT — trend weak"
    else:
        signal = "NO TRADE"

    # ATR-based planning levels; these are scenario levels, not guaranteed fills.
    stop = max(0.01, price - 1.5 * atr)
    risk_per_share = max(price - stop, 0.01)
    target = price + 2.0 * risk_per_share
    invalidation = stop
    return {
        "Ticker": symbol, "Trading 212 ticker": item["ticker"],
        "Company": item.get("name", item.get("shortName", "")),
        "Price ($)": price, "Day change (%)": day_change,
        "Avg daily volume (20d)": int(avg_daily_vol),
        "Latest 5m volume": int(vol.iloc[-1]), "Relative volume": rvol,
        "VWAP ($)": vwap, "EMA 9 ($)": float(ema9.iloc[-1]), "EMA 20 ($)": float(ema20.iloc[-1]),
        "RSI 14": rsi_now, "MACD bullish": macd_up,
        "Breakout": breakout or opening_break, "Score": score, "Signal": signal,
        "Indicative stop ($)": stop, "Indicative target ($)": target,
        "Last completed bar (UTC)": d.time.iloc[-1].strftime("%Y-%m-%d %H:%M UTC"),
        "Signal reasons": ", ".join(k for k, v in components.items() if v > 0),
    }


def scan_batch(batch):
    now = datetime.now(timezone.utc)
    symbols = batch["alpaca_symbol"].tolist()
    intra = fetch_bars(symbols, "5Min", now - timedelta(days=5), now, 10000)
    daily = fetch_bars(symbols, "1Day", now - timedelta(days=45), now, 10000)
    rows = []
    for _, item in batch.iterrows():
        result = analyse_symbol(item, intra, daily, now)
        if result:
            rows.append(result)
    return rows


def chart_data(symbol, period):
    now = datetime.now(timezone.utc)
    settings = {"1D": ("1Min", 1), "5D": ("5Min", 5), "1M": ("30Min", 31),
                "3M": ("1Day", 93), "1Y": ("1Day", 366)}
    tf, days = settings[period]
    payload = fetch_bars([symbol], tf, now - timedelta(days=days), now, 10000)
    return frame_for(payload, symbol), tf


with st.sidebar:
    st.header("Your preset strategy")
    st.write("**Fast US momentum · $1–$20 · minutes to hours**")
    st.caption("Preset filters are applied automatically. Use Advanced controls only if you deliberately want to change them.")
    with st.expander("Advanced filter overrides"):
        min_price = st.number_input("Minimum price ($)", min_value=0.01, value=float(PRESET["min_price"]))
        max_price = st.number_input("Maximum price ($)", min_value=0.1, value=float(PRESET["max_price"]))
        min_avg_vol = st.number_input("Minimum 20-day average daily volume", min_value=0, value=PRESET["min_avg_daily_volume"], step=100000)
        min_rvol = st.number_input("Minimum relative 5m volume", min_value=0.1, value=float(PRESET["min_relative_volume"]), step=0.1)
        min_score = st.slider("Minimum setup score", min_value=0, max_value=100, value=PRESET["min_score"])
    batch_size = st.selectbox("Stocks per batch", [10, 20, 30], index=1)

for k, v in {"universe": None, "results": pd.DataFrame(), "cursor": 0,
             "scanned": 0, "selected": None, "errors": [], "last_scan": None}.items():
    if k not in st.session_state:
        st.session_state[k] = v

t212_ok = bool(secret("TRADING212_API_KEY") and secret("TRADING212_API_SECRET"))
alpaca_ok = bool(secret("ALPACA_API_KEY") and (secret("ALPACA_SECRET_KEY") or secret("ALPACA_API_SECRET")))
a, b, c = st.columns(3)
a.metric("Trading 212 API", "Ready" if t212_ok else "Needs credentials / CSV")
b.metric("Alpaca data", "Ready" if alpaca_ok else "Needs credentials")
c.metric("Market feed", "IEX · Basic")

csv_file = st.file_uploader("Optional Trading 212 instrument CSV", type="csv")
csv_df = None
if csv_file:
    csv_df = pd.read_csv(csv_file)
    required = {"ticker", "type", "currencyCode"}
    if not required.issubset(csv_df.columns):
        st.error("CSV must contain ticker, type, currencyCode columns.")
        csv_df = None
    else:
        csv_df = csv_df[(csv_df.type == "STOCK") & (csv_df.currencyCode == "USD")]

x, y = st.columns(2)
if x.button("Load / refresh verified universe", type="primary", use_container_width=True):
    try:
        t212_instruments.clear()
        alpaca_assets.clear()
        st.session_state.universe = verified_universe(csv_df)
        st.session_state.results = pd.DataFrame()
        st.session_state.cursor = 0
        st.session_state.scanned = 0
        st.session_state.errors = []
        st.success(f"{len(st.session_state.universe):,} verified Trading 212 / Alpaca US stock matches loaded.")
    except Exception as e:
        st.error(f"Universe load failed: {e}")
if y.button("Clear scan results", use_container_width=True):
    st.session_state.results = pd.DataFrame()
    st.session_state.cursor = 0
    st.session_state.scanned = 0
    st.session_state.last_scan = None
    st.rerun()

u = st.session_state.universe
if u is not None:
    st.metric("Verified eligible stocks", f"{len(u):,}")
    if not u.empty and alpaca_ok:
        st.caption(f"Scanned {st.session_state.scanned:,} / {len(u):,} this rotation · {batch_size} per batch.")
        if st.button("🔎 Scan next batch", type="primary", use_container_width=True):
            try:
                start = st.session_state.cursor
                end = min(start + batch_size, len(u))
                rows = scan_batch(u.iloc[start:end])
                if rows:
                    old = st.session_state.results
                    new = pd.DataFrame(rows)
                    st.session_state.results = (pd.concat([old, new], ignore_index=True)
                                                if not old.empty else new).drop_duplicates("Ticker", keep="last")
                st.session_state.scanned += end - start
                st.session_state.cursor = 0 if end >= len(u) else end
                st.session_state.last_scan = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                st.success(f"Batch checked: {end-start}; returned usable analysis for {len(rows)} stocks.")
            except Exception as e:
                st.session_state.errors.append(str(e))
                st.error(str(e))
        if st.button("Reset full-market rotation"):
            st.session_state.cursor = 0
            st.session_state.scanned = 0
            st.session_state.results = pd.DataFrame()
            st.session_state.errors = []
            st.rerun()

r = st.session_state.results
if not r.empty:
    f = r[(r["Price ($)"] >= min_price) & (r["Price ($)"] <= max_price) &
          (r["Avg daily volume (20d)"] >= min_avg_vol) &
          (r["Latest 5m volume"] >= PRESET["min_latest_5m_volume"]) &
          (r["Relative volume"] >= min_rvol) & (r["Score"] >= min_score)].copy()
    f = f.sort_values(["Score", "Relative volume"], ascending=False)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Successfully analysed", len(r))
    m2.metric("Passing preset filters", len(f))
    m3.metric("Confirmed buy setups", int((f["Signal"] == "BUY SETUP — confirmed").sum()))
    m4.metric("Highest confluence score", f"{int(r['Score'].max())}/100")
    if st.session_state.last_scan:
        st.caption(f"Last scan completed: {st.session_state.last_scan}. The timestamp on each row is the last completed market-data bar.")
    st.subheader("Stocks passing your preset")
    st.caption("Select a row to inspect its chart, indicator readings, signal reasons and risk levels.")
    cols = ["Ticker", "Price ($)", "Day change (%)", "Relative volume", "RSI 14", "Score", "Signal", "Indicative stop ($)", "Indicative target ($)", "Last completed bar (UTC)"]
    shown = f[cols].copy()
    for col in ["Price ($)", "Day change (%)", "Relative volume", "RSI 14", "Score", "Indicative stop ($)", "Indicative target ($)"]:
        shown[col] = shown[col].round(2)
    event = st.dataframe(shown, use_container_width=True, hide_index=True,
                         on_select="rerun", selection_mode="single-row", key="stocks")
    selected = event.selection.rows
    if selected:
        st.session_state.selected = str(f.iloc[selected[0]]["Ticker"])
        st.rerun()
    if f.empty:
        st.info("No stocks currently meet every preset filter. That is a valid result; don't force a trade. Scan more batches or wait for better conditions.")

st.divider()
st.subheader("Individual stock analysis")
if not r.empty:
    choices = sorted(r.Ticker.unique().tolist())
    current = st.session_state.selected
    if current not in choices:
        current = choices[0]
    symbol = st.selectbox("Select a stock", choices, index=choices.index(current))
    st.session_state.selected = symbol
    item = r[r.Ticker == symbol].iloc[-1]
    st.markdown(f"### {item.get('Company', '')} · `{symbol}`")
    st.markdown(f"**Signal:** {item['Signal']}  ·  **Confluence score:** {int(item['Score'])}/100")
    st.write("**Why it scored:** " + (item.get("Signal reasons") or "No positive confirmations"))
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Last scanned price", f"${item['Price ($)']:.4f}")
    q2.metric("Relative volume", f"{item['Relative volume']:.2f}x")
    q3.metric("RSI 14", f"{item['RSI 14']:.1f}")
    q4.metric("VWAP", f"${item['VWAP ($)']:.4f}")
    q5, q6, q7 = st.columns(3)
    q5.metric("Indicative invalidation / stop", f"${item['Indicative stop ($)']:.4f}")
    q6.metric("Indicative 2R target", f"${item['Indicative target ($)']:.4f}")
    q7.metric("20-day avg daily volume", f"{item['Avg daily volume (20d)']:,}")
    st.caption("Stop = 1.5 × average 14-bar range below the latest completed close; target = 2R. These are planning estimates, not guaranteed execution prices.")
    period = st.radio("Chart period", ["1D", "5D", "1M", "3M", "1Y"], index=1, horizontal=True)
    auto_live = st.toggle("Auto-refresh selected stock chart every 30 seconds", value=False)
    if auto_live:
        st_autorefresh(interval=30_000, key=f"chart_refresh_{symbol}")
    try:
        d, tf = chart_data(symbol, period)
        if d.empty:
            st.warning("No IEX chart bars returned for this symbol / period.")
        else:
            fig = go.Figure(go.Candlestick(x=d.time, open=d.o, high=d.h, low=d.l, close=d.c, name=symbol))
            fig.add_trace(go.Scatter(x=d.time, y=d.c.ewm(span=9, adjust=False).mean(), name="EMA 9", line={"width": 1.3}))
            fig.add_trace(go.Scatter(x=d.time, y=d.c.ewm(span=20, adjust=False).mean(), name="EMA 20", line={"width": 1.3}))
            fig.update_layout(template="plotly_dark", height=430, xaxis_rangeslider_visible=False,
                              yaxis_title="USD", xaxis_title="Time (UTC)")
            st.plotly_chart(fig, use_container_width=True)
            vf = go.Figure(go.Bar(x=d.time, y=d.v, name="Volume"))
            vf.update_layout(template="plotly_dark", height=200, yaxis_title="Shares traded")
            st.plotly_chart(vf, use_container_width=True)
            st.caption(f"Interval: {tf} · Last returned bar: {d.time.iloc[-1].strftime('%Y-%m-%d %H:%M UTC')} · Alpaca IEX.")
    except Exception as e:
        st.error(f"Chart request failed: {e}")
    st.markdown("**Verified Trading 212 ticker**")
    st.code(str(item["Trading 212 ticker"]))
    st.link_button("Open Trading 212", "https://www.trading212.com/", use_container_width=True)
    st.caption("Copy the exact ticker above and search it in Trading 212. No unverified per-stock deep link is fabricated.")
else:
    st.info("Load the verified universe and scan batches. Select a result to view its chart and analysis.")

with st.expander("How the preset strategy works"):
    st.markdown("""
    **Universe and liquidity**
    - Only USD stocks present in the Trading 212 instrument list and matched to Alpaca active/tradable US equities.
    - Share price $1–$20; 20-session average daily volume at least 500,000 shares.
    - Relative 5-minute volume at least 1.5× the preceding 20 completed 5-minute bars.

    **Common technical methods combined**
    - VWAP: price above session VWAP suggests intraday buyers are in control.
    - EMA 9/20: short-term trend alignment.
    - RSI 14: momentum filter; avoids treating very overbought readings as fresh entries.
    - MACD: momentum confirmation.
    - Breakout: price above recent 5-minute highs or the first 15-minute opening range high.
    - Higher lows and positive session direction add supporting points.

    **Signal interpretation**
    - BUY SETUP — confirmed: 70+ score plus VWAP, EMA, volume, RSI and breakout confirmation.
    - WATCH — developing: 55+ score with trend support, but not all entry conditions are present.
    - AVOID / EXIT: price below VWAP with weak EMA trend.
    - NO TRADE: insufficient confluence. No signal is a valid outcome.

    The score is a transparent rule-based confluence score, **not a statistically calibrated probability**. It must be forward-tested and paper-traded before risking money. The app does not place orders.
    """)

if st.session_state.errors:
    with st.expander("Scan diagnostics"):
        for e in st.session_state.errors[-15:]:
            st.write("• " + e)

st.divider()
st.caption("Data limitation: Alpaca Basic IEX is a partial-market feed, not consolidated US exchange data. It can be delayed/incomplete versus Trading 212, especially for small caps. The scanner cannot verify Trading 212 live bid/ask spread or order-book depth from this feed. Signals are educational research, not financial advice or guaranteed predictions. Never enter solely from a scanner signal.")
