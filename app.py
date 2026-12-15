import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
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
.stApp {background:#0b1220;}
[data-testid="stMetric"] {background:#111c2e;padding:14px;border:1px solid #24334a;border-radius:12px;}
.small-note {color:#9caec4;font-size:.88rem;}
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
    ))[:30]
    st.caption(f"{len(symbols)} symbols selected")
    st.divider()
    st.caption("Market data feed: Alpaca IEX. This is not the full US consolidated feed.")

api_key = st.secrets.get("ALPACA_API_KEY", "")
secret_key = st.secrets.get("ALPACA_SECRET_KEY", "")

if not api_key or not secret_key:
    st.info("Connect market data to start scanning.")
    st.markdown("""
    **Setup needed**
    1. Create an Alpaca account.
    2. Generate API credentials.
    3. In Streamlit, open **Manage app → Settings → Secrets** and add:

    ```toml
    ALPACA_API_KEY = "your_key_here"
    ALPACA_SECRET_KEY = "your_secret_here"
    ```

    Keep credentials private. Never add them to GitHub or share them in chat.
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
    request = StockBarsRequest(
        symbol_or_symbols=list(tickers),
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        feed=DataFeed.IEX,
    )
    bars = data_client.get_stock_bars(request).df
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

def quote_spread_percent(snapshot, price):
    quote = getattr(snapshot, "latest_quote", None)
    if quote is None or not price:
        return None
    bid = getattr(quote, "bid_price", None)
    ask = getattr(quote, "ask_price", None)
    if bid and ask and bid > 0 and ask >= bid:
        return (float(ask) - float(bid)) / price * 100
    return None

def snapshot_price(snapshot):
    trade = getattr(snapshot, "latest_trade", None)
    if trade is not None and getattr(trade, "price", None):
        return float(trade.price)
    quote = getattr(snapshot, "latest_quote", None)
    if quote is not None:
        bid = getattr(quote, "bid_price", None)
        ask = getattr(quote, "ask_price", None)
        if bid and ask and bid > 0 and ask > 0:
            return (float(bid) + float(ask)) / 2
    return None

def score_signal(day_change, rvol, momentum, spread):
    score = 0
    if rvol is not None and rvol >= 2.0:
        score += 30
    elif rvol is not None and rvol >= 1.5:
        score += 20
    elif rvol is not None and rvol >= 1.2:
        score += 10
    if momentum is not None and momentum >= 0.5:
        score += 25
    elif momentum is not None and momentum > 0:
        score += 15
    if day_change is not None and day_change >= 3:
        score += 20
    elif day_change is not None and day_change >= 1:
        score += 10
    if spread is not None and spread <= 0.15:
        score += 15
    elif spread is not None and spread <= 0.35:
        score += 8
    if momentum is not None and momentum < -0.5:
        score -= 15
    return max(0, min(100, score))

now_ny = datetime.now(ZoneInfo("America/New_York"))
session_open = now_ny.replace(hour=9, minute=30, second=0, microsecond=0)
session_close = now_ny.replace(hour=16, minute=0, second=0, microsecond=0)
regular_session = now_ny.weekday() < 5 and session_open <= now_ny <= session_close
elapsed_minutes = max(1, min(390, int((now_ny - session_open).total_seconds() / 60))) if regular_session else 390

try:
    with st.spinner("Requesting Alpaca stock snapshots…"):
        snapshot_request = StockSnapshotRequest(
            symbol_or_symbols=symbols,
            feed=DataFeed.IEX
        )
        snapshots = client.get_stock_snapshot(snapshot_request)
        average_volumes = average_daily_volumes(api_key, secret_key, tuple(symbols))
except Exception as exc:
    st.error("The market-data request failed. Check your Alpaca credentials, data permissions and connection.")
    st.caption(f"Technical detail: {type(exc).__name__}: {exc}")
    st.stop()

if "price_history" not in st.session_state:
    st.session_state.price_history = {}

rows = []
for ticker in symbols:
    snapshot = snapshots.get(ticker)
    if snapshot is None:
        continue

    price = snapshot_price(snapshot)
    daily_bar = getattr(snapshot, "daily_bar", None)
    previous_bar = getattr(snapshot, "previous_daily_bar", None)
    if price is None or daily_bar is None or previous_bar is None:
        continue

    previous_close = float(getattr(previous_bar, "close", 0) or 0)
    if previous_close <= 0:
        continue

    day_change = (price - previous_close) / previous_close * 100
    day_volume = float(getattr(daily_bar, "volume", 0) or 0)
    avg_volume = average_volumes.get(ticker, 0.0)
    expected_volume = avg_volume * elapsed_minutes / 390 if avg_volume and regular_session else avg_volume
    rvol = day_volume / expected_volume if expected_volume else None
    spread = quote_spread_percent(snapshot, price)

    history = st.session_state.price_history.setdefault(ticker, [])
    current_time = time.time()
    history.append((current_time, price))
    history[:] = [(t, p) for t, p in history if current_time - t <= 600]
    prior = next(((t, p) for t, p in history if current_time - t >= 240), None)
    momentum = ((price - prior[1]) / prior[1] * 100) if prior and prior[1] else None

    score = score_signal(day_change, rvol, momentum, spread)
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
        "Day change (%)": day_change,
        "Relative volume": rvol,
        "Observed momentum (%)": momentum,
        "Spread (%)": spread,
        "Score / 100": score,
        "Signal": signal,
        "Day volume": int(day_volume),
    })

df = pd.DataFrame(rows)
if df.empty:
    st.warning("No usable snapshots were returned. Check the symbols or try again during US market hours.")
    st.stop()

df = df[(df["Price ($)"] >= min_price) & (df["Price ($)"] <= max_price)]
df = df[df["Day change (%)"] >= min_daily_change]
df = df[(df["Relative volume"].isna()) | (df["Relative volume"] >= min_rvol)]
df = df.sort_values(["Score / 100", "Relative volume"], ascending=False, na_position="last")

a, b, c, d = st.columns(4)
a.metric("Stocks passing filters", len(df))
b.metric("Strong momentum watches", int((df["Score / 100"] >= 70).sum()))
c.metric("Highest score", f"{int(df['Score / 100'].max())}/100" if len(df) else "—")
d.metric("US market", "OPEN" if regular_session else "CLOSED")

st.caption(
    f"Last checked: {datetime.now().strftime('%H:%M:%S')} UK time. "
    f"Refresh interval: {refresh_seconds}s. "
    "Momentum builds after the scanner has collected observations for at least four minutes."
)

if not regular_session:
    st.warning("US regular trading session is closed. Current prices may be stale; intraday volume comparisons are not meaningful outside the session.")

st.subheader("Scanner results")
if df.empty:
    st.info("No symbols currently meet your filters. Try lowering the minimum daily change or relative volume.")
else:
    display = df.copy()
    for column in ["Price ($)", "Day change (%)", "Relative volume", "Observed momentum (%)", "Spread (%)"]:
        display[column] = display[column].map(lambda value: "—" if pd.isna(value) else f"{value:,.2f}")
    st.dataframe(display, use_container_width=True, hide_index=True)

st.subheader("How to read the scanner")
st.markdown("""
- **Relative volume:** estimated current-session volume versus average daily volume scaled by elapsed regular-session time.
- **Observed momentum:** price change since an earlier observation collected by this app at least four minutes earlier. It is not available immediately after startup.
- **Spread:** quoted bid/ask spread as a percentage of estimated share price.
- **Score:** a simple ranking heuristic, not a probability of profit or a buy recommendation.
""")

st.warning(
    "This starter scans only your selected watchlist (up to 30 symbols), not every US listing or every Trading 212 instrument. "
    "Alpaca IEX data is not the full consolidated US market feed; prices, quotes and volume may differ from Trading 212. "
    "Verify the live instrument, quote and spread in Trading 212. No orders are placed automatically."
)

st_autorefresh(interval=refresh_seconds * 1000, key="scanner_refresh")
