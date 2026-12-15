import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.enums import DataFeed
from from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame

st.set_page_config(page_title="Parkes Stock Scanner", page_icon="📈", layout="wide")

DEFAULT_SYMBOLS = [
    "NVDA", "AMD", "TSLA", "PLTR", "SOFI", "HOOD", "MARA", "RIOT",
    "IONQ", "RGTI", "SOUN", "BBAI", "HIMS", "RKLB", "ASTS", "ONDS",
    "JOBY", "ACHR", "OPEN", "LCID", "NIO", "BTBT", "WULF", "CLSK",
    "SMCI", "MSTR", "UPST", "AFRM", "RIVN", "DKNG"
]

st.markdown("""
<style>
    .stApp {background: #0b1220;}
    [data-testid="stMetric"] {background:#111c2e;padding:14px;border:1px solid #24334a;border-radius:12px;}
    div[data-testid="stDataFrame"] {border:1px solid #24334a;border-radius:10px;}
    .small-note {color:#9caec4;font-size:0.88rem;}
</style>
""", unsafe_allow_html=True)

st.title("📈 Parkes Stock Scanner")
st.caption("US equities • Momentum and unusual-volume watchlist • Research signals only")

with st.sidebar:
    st.header("Scanner settings")
    refresh_seconds = st.select_slider("Refresh interval", options=[30, 60, 90, 120], value=60)
    min_price, max_price = st.slider("Share price range (USD)", 1.0, 300.0, (2.0, 50.0), step=1.0)
    min_daily_change = st.slider("Minimum daily change (%)", -5.0, 15.0, 2.0, step=0.5)
    min_rvol = st.slider("Minimum relative volume", 0.5, 5.0, 1.5, step=0.1)
    st.divider()
    st.subheader("Watchlist")
    symbols_text = st.text_area(
        "Enter up to 30 US ticker symbols, separated by commas",
        value=", ".join(DEFAULT_SYMBOLS),
        height=150
    )
    symbols = list(dict.fromkeys(
        s.strip().upper() for s in symbols_text.replace("\n", ",").split(",") if s.strip()
    ))
    if len(symbols) > 30:
        st.warning("The free Alpaca data connection is limited to a 30-symbol starter watchlist. Only the first 30 are used.")
        symbols = symbols[:30]
    st.caption(f"{len(symbols)} symbols selected")
    st.divider()
    st.caption("Data feed: Alpaca IEX. This is not the full US consolidated market feed.")

api_key = st.secrets.get("ALPACA_API_KEY", "")
secret_key = st.secrets.get("ALPACA_SECRET_KEY", "")

if not api_key or not secret_key:
    st.info("Connect market data to start scanning.")
    st.markdown("""
    **Setup needed**
    1. Create a free account at [Alpaca](https://alpaca.markets/).
    2. Create or copy your market-data API key and secret.
    3. In your Streamlit app, open **Settings → Secrets** and add:

    ```toml
    ALPACA_API_KEY = "your_key_here"
    ALPACA_SECRET_KEY = "your_secret_here"
    ```

    Never paste API credentials into a public GitHub file or share them in chat.
    """)
    st.stop()

if not symbols:
    st.warning("Add at least one ticker symbol in the sidebar.")
    st.stop()

@st.cache_resource
def get_client(key, secret):
    return StockHistoricalDataClient(key, secret)

client = get_client(api_key, secret_key)

@st.cache_data(ttl=900, show_spinner=False)
def average_daily_volumes(key, secret, tickers):
    data_client = StockHistoricalDataClient(key, secret)
    end = datetime.now(timezone.utc) - timedelta(days=1)
    start = end - timedelta(days=45)
    req = StockBarsRequest(
        symbol_or_symbols=list(tickers),
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        feed=DataFeed.IEX,
    )
    bars = data_client.get_stock_bars(req).df
    if bars.empty:
        return {}
    result = {}
    for ticker in tickers:
        try:
            series = bars.xs(ticker, level="symbol")["volume"].tail(20)
            result[ticker] = float(series.mean()) if len(series) else 0.0
        except (KeyError, ValueError):
            result[ticker] = 0.0
    return result

def get_price(snapshot):
    trade = getattr(snapshot, "latest_trade", None)
    quote = getattr(snapshot, "latest_quote", None)
    if trade is not None and getattr(trade, "price", None):
        return float(trade.price)
    if quote is not None:
        bid = getattr(quote, "bid_price", None)
        ask = getattr(quote, "ask_price", None)
        if bid and ask and bid > 0 and ask > 0:
            return (float(bid) + float(ask)) / 2
    return None

def get_spread_pct(snapshot, price):
    quote = getattr(snapshot, "latest_quote", None)
    if quote is None or not price:
        return None
    bid = getattr(quote, "bid_price", None)
    ask = getattr(quote, "ask_price", None)
    if bid and ask and bid > 0 and ask >= bid:
        return ((float(ask) - float(bid)) / price) * 100
    return None

def score_row(daily_change, rvol, momentum_5m, spread):
    score = 0
    if rvol is not None and rvol >= 2.0: score += 30
    elif rvol is not None and rvol >= 1.5: score += 20
    elif rvol is not None and rvol >= 1.2: score += 10
    if momentum_5m is not None and momentum_5m >= 0.5: score += 25
    elif momentum_5m is not None and momentum_5m > 0: score += 15
    if daily_change is not None and daily_change >= 3: score += 20
    elif daily_change is not None and daily_change >= 1: score += 10
    if spread is not None and spread <= 0.15: score += 15
    elif spread is not None and spread <= 0.35: score += 8
    if momentum_5m is not None and momentum_5m < -0.5: score -= 15
    return max(0, min(100, score))

now_ny = datetime.now(ZoneInfo("America/New_York"))
market_open = now_ny.replace(hour=9, minute=30, second=0, microsecond=0)
market_close = now_ny.replace(hour=16, minute=0, second=0, microsecond=0)
is_regular_session = now_ny.weekday() < 5 and market_open <= now_ny <= market_close
elapsed_minutes = max(1, min(390, int((now_ny - market_open).total_seconds() / 60))) if is_regular_session else 390

try:
    with st.spinner("Checking market snapshots…"):
        snapshot_request = StockSnapshotRequest(symbol_or_symbols=symbols, feed=DataFeed.IEX)
snapshots = client.get_stock_snapshot(snapshot_request)
        avg_vols = average_daily_volumes(api_key, secret_key, tuple(symbols))
except Exception as exc:
    st.error("The market-data request failed. Check your API keys, connection and data-plan permissions.")
    st.caption(f"Technical detail: {type(exc).__name__}: {exc}")
    st.stop()

if "price_history" not in st.session_state:
    st.session_state.price_history = {}

rows = []
for ticker in symbols:
    snap = snapshots.get(ticker)
    if snap is None:
        continue
    price = get_price(snap)
    daily = getattr(snap, "daily_bar", None)
    prev = getattr(snap, "previous_daily_bar", None)
    if price is None or daily is None or prev is None or not getattr(prev, "close", None):
        continue

    previous_close = float(prev.close)
    daily_change = ((price - previous_close) / previous_close) * 100 if previous_close else None
    day_volume = float(getattr(daily, "volume", 0) or 0)
    average_volume = avg_vols.get(ticker, 0.0)
    expected_volume = average_volume * (elapsed_minutes / 390) if average_volume and is_regular_session else average_volume
    rvol = (day_volume / expected_volume) if expected_volume else None
    spread = get_spread_pct(snap, price)

    history = st.session_state.price_history.setdefault(ticker, [])
    stamp = time.time()
    history.append((stamp, price))
    history[:] = [(t, p) for t, p in history if stamp - t <= 600]
    earlier = next(((t, p) for t, p in history if stamp - t >= 240), None)
    momentum = ((price - earlier[1]) / earlier[1] * 100) if earlier and earlier[1] else None

    score = score_row(daily_change, rvol, momentum, spread)
    if score >= 70:
        signal = "Strong momentum watch"
    elif score >= 50:
        signal = "Developing"
    elif momentum is not None and momentum < -0.5:
        signal = "Pullback / weakening"
    else:
        signal = "Watch"

    rows.append({
        "Ticker": ticker,
        "Price ($)": price,
        "Day change (%)": daily_change,
        "Relative volume": rvol,
        "5-min momentum (%)": momentum,
        "Spread (%)": spread,
        "Score / 100": score,
        "Signal": signal,
        "Day volume": int(day_volume),
    })

df = pd.DataFrame(rows)
if df.empty:
    st.warning("No usable snapshots returned for these symbols. Check tickers or try during US market hours.")
    st.stop()

df = df[(df["Price ($)"] >= min_price) & (df["Price ($)"] <= max_price)]
df = df[df["Day change (%)"] >= min_daily_change]
if "Relative volume" in df:
    df = df[(df["Relative volume"].isna()) | (df["Relative volume"] >= min_rvol)]
df = df.sort_values(["Score / 100", "Relative volume"], ascending=False)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Stocks passing filters", len(df))
c2.metric("Strong momentum watches", int((df["Score / 100"] >= 70).sum()))
c3.metric("Highest score", f"{int(df['Score / 100'].max())}/100" if len(df) else "—")
c4.metric("US market", "OPEN" if is_regular_session else "CLOSED")

st.caption(
    f"Last checked: {datetime.now().strftime('%H:%M:%S')} local UK time. "
    f"Auto-refresh: {refresh_seconds}s. "
    "Outside regular US hours, relative-volume comparisons are not intraday signals."
)

if not is_regular_session:
    st.warning("US regular trading session is currently closed. Prices and signals may be stale or reflect the latest available IEX data.")

st.subheader("Scanner results")
if len(df):
    display = df.copy()
    for col in ["Price ($)", "Day change (%)", "Relative volume", "5-min momentum (%)", "Spread (%)"]:
        display[col] = display[col].map(lambda x: "—" if pd.isna(x) else f"{x:,.2f}")
    st.dataframe(display, use_container_width=True, hide_index=True)
else:
    st.info("No stocks currently meet your selected filters. Try reducing the minimum daily change or relative volume.")

st.subheader("How to interpret the score")
st.markdown("""
- **Relative volume:** estimated current-session volume compared with the average expected volume by this point in the session.
- **5-minute momentum:** change since an earlier scanner observation at least four minutes old. It builds after the scanner has been running.
- **Spread:** quoted bid/ask spread as a percentage of the estimated share price.
- **Score:** a simple ranking rule, not a probability of success and not a buy recommendation.
""")

st.warning(
    "Important limitations: this starter version scans only the symbols in your watchlist, not every US listing or every Trading 212 instrument. "
    "Alpaca's free Basic equity feed is IEX-only and has limited market coverage; quotes, volume and signals can differ from the full US market and Trading 212. "
    "Check the instrument, spread and live chart in Trading 212 before considering a trade. No orders are placed automatically."
)

st_autorefresh(interval=refresh_seconds * 1000, key="scanner_refresh")
