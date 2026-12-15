import math
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# Parkes Stock Scanner — rotating US equity discovery + research dashboard.
# Free Alpaca Basic feed is IEX-only. This app does not place trades.

st.set_page_config(page_title="Parkes Stock Scanner", page_icon="📈", layout="wide")

st.markdown("""
<style>
.stApp {background:#0b1220;}
[data-testid="stMetric"] {background:#111c2e;padding:12px;border:1px solid #24334a;border-radius:12px;}
div[data-testid="stDataFrame"] {border:1px solid #24334a;border-radius:10px;}
.small-note {color:#9caec4;font-size:.88rem;}
</style>
""", unsafe_allow_html=True)

st.title("📈 Parkes Stock Scanner")
st.caption("Trading 212-verified US stocks only • Momentum, volume and price analysis • Research signals only")

# ---------- Sidebar controls ----------
with st.sidebar:
    st.header("Scanner settings")
    refresh_seconds = st.select_slider("Refresh interval", options=[60, 90, 120, 180, 300], value=120)
    batch_size = st.select_slider("Symbols per scan", options=[50, 100, 150, 200], value=100)
    st.divider()
    st.subheader("Opportunity filters")
    min_price, max_price = st.slider("Share price (USD)", 0.01, 500.0, (0.50, 50.0), step=0.50)
    min_change = st.slider("Minimum daily change (%)", -20.0, 30.0, -5.0, step=0.5)
    min_rvol = st.slider("Minimum relative volume", 0.0, 10.0, 0.5, step=0.1)
    min_score = st.slider("Minimum signal score", 0, 100, 0, step=5)
    exchange_filter = st.multiselect(
        "Exchanges",
        ["NASDAQ", "NYSE", "NYSEARCA", "NYSEAMERICAN", "IEXG", "BATS", "OTHER"],
        default=[]
    )
    st.divider()
    st.caption("Only instruments returned by Trading 212 as US-dollar STOCK listings are eligible. Alpaca availability alone never qualifies a ticker.")

# ---------- Credentials and API ----------
api_key = st.secrets.get("ALPACA_API_KEY", "")
secret_key = st.secrets.get("ALPACA_SECRET_KEY", "")
t212_key = st.secrets.get("TRADING212_API_KEY", "")
t212_secret = st.secrets.get("TRADING212_API_SECRET", "")

if not api_key or not secret_key:
    st.error("Alpaca credentials are missing. Add ALPACA_API_KEY and ALPACA_SECRET_KEY under Streamlit → Manage app → Settings → Secrets.")
    st.stop()

HEADERS = {"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret_key}
TRADING_BASE = "https://paper-api.alpaca.markets"
DATA_BASE = "https://data.alpaca.markets"
T212_BASE = "https://live.trading212.com/api/v0"

def api_get(url, params=None, timeout=35):
    response = requests.get(url, headers=HEADERS, params=params, timeout=timeout)
    if response.status_code == 429:
        raise RuntimeError("Alpaca rate limit reached (HTTP 429). Increase the refresh interval or reduce batch size.")
    if response.status_code >= 400:
        raise RuntimeError(f"Alpaca HTTP {response.status_code}: {response.text[:450]}")
    return response.json()


@st.cache_data(ttl=600, show_spinner=False)
def get_t212_instruments(key, secret):
    """Trading 212's own instrument directory; refreshed every 10 minutes."""
    response = requests.get(
        f"{T212_BASE}/equity/metadata/instruments",
        auth=(key, secret),
        timeout=45,
    )
    if response.status_code == 429:
        raise RuntimeError("Trading 212 instrument-directory rate limit reached. Wait before refreshing.")
    if response.status_code >= 400:
        raise RuntimeError(f"Trading 212 API HTTP {response.status_code}: {response.text[:350]}")
    data = response.json()
    if not isinstance(data, list):
        raise RuntimeError("Trading 212 returned an unexpected instrument-directory format.")
    return pd.DataFrame(data)


def load_verified_universe():
    """Fail closed unless a live T212 directory or an explicit T212 export is supplied."""
    if t212_key and t212_secret:
        source = "Trading 212 live instrument directory"
        t212 = get_t212_instruments(t212_key, t212_secret)
    else:
        uploaded = st.file_uploader(
            "Upload a Trading 212 instrument-list CSV (fallback)",
            type=["csv"],
            help="CSV must contain ticker, type and currencyCode columns copied from Trading 212's official instrument directory. Only STOCK + USD rows are accepted.",
        )
        if uploaded is None:
            st.error("Trading 212 verification is not configured. Add a read-only Trading 212 API key in Streamlit Secrets, or upload the official instrument-list CSV. The scanner is paused rather than guessing availability.")
            st.code('TRADING212_API_KEY = "your_read_only_key"\nTRADING212_API_SECRET = "your_read_only_secret"', language="toml")
            st.stop()
        try:
            t212 = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read the Trading 212 CSV: {exc}")
            st.stop()
        source = "Uploaded Trading 212 instrument CSV"

    required = {"ticker", "type", "currencyCode"}
    missing = required - set(t212.columns)
    if missing:
        st.error("Trading 212 instrument list is missing required columns: " + ", ".join(sorted(missing)))
        st.stop()

    t212 = t212.copy()
    t212["ticker"] = t212["ticker"].astype(str).str.strip().str.upper()
    t212["type"] = t212["type"].astype(str).str.strip().str.upper()
    t212["currencyCode"] = t212["currencyCode"].astype(str).str.strip().str.upper()
    # Trading 212's instrument identifier for US listings is e.g. AAPL_US_EQ.
    # Requiring this suffix prevents an ambiguous bare ticker from another market.
    t212 = t212[
        t212["type"].eq("STOCK")
        & t212["currencyCode"].eq("USD")
        & t212["ticker"].str.endswith("_US_EQ")
    ].copy()
    if t212.empty:
        st.error("No US-dollar STOCK instruments were found in the Trading 212 directory.")
        st.stop()
    t212["symbol"] = t212["ticker"].str.removesuffix("_US_EQ")
    t212 = t212.drop_duplicates("symbol")
    return t212, source

@st.cache_data(ttl=86400, show_spinner=False)
def get_assets(key, secret):
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    r = requests.get(
        f"{TRADING_BASE}/v2/assets",
        headers=headers,
        params={"status": "active", "asset_class": "us_equity"},
        timeout=45,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"Asset directory HTTP {r.status_code}: {r.text[:400]}")
    data = r.json()
    frame = pd.DataFrame([{
        "symbol": x.get("symbol", ""),
        "name": x.get("name", ""),
        "exchange": (x.get("exchange") or "OTHER").upper(),
        "tradable": bool(x.get("tradable", False)),
    } for x in data if x.get("symbol")])
    return frame.drop_duplicates("symbol").reset_index(drop=True)

try:
    with st.spinner("Loading Alpaca's active US equity directory…"):
        assets = get_assets(api_key, secret_key)
except Exception as exc:
    st.error("Unable to load the US equity directory.")
    st.code(str(exc))
    st.stop()

try:
    with st.spinner("Checking the Trading 212 instrument directory…"):
        t212_instruments, verification_source = load_verified_universe()
except Exception as exc:
    st.error("Could not verify Trading 212 instrument availability. Scanner paused safely.")
    st.code(str(exc))
    st.stop()

# Strict intersection: a ticker must be in Trading 212's STOCK/USD directory AND
# Alpaca's active/tradable US-equity list before it can be price-scanned.
otc_assets = assets[assets["exchange"].eq("OTC")].copy()
listed = assets[~assets["exchange"].eq("OTC") & assets["tradable"]].copy()
listed = listed.merge(
    t212_instruments[["symbol", "ticker", "name", "isin"]].rename(
        columns={"ticker": "Trading 212 ticker", "name": "Trading 212 name"}
    ),
    on="symbol",
    how="inner",
)
listed = listed.sort_values("symbol").reset_index(drop=True)
universe_count = len(listed)

st.success(f"Trading 212 verification active · {len(t212_instruments):,} US STOCK instruments in its directory · {universe_count:,} also match Alpaca's active tradable US-equity feed.")
st.caption(f"Eligibility source: {verification_source}. Trading 212 directory data is refreshed every 10 minutes; availability can still change between checks.")

if universe_count == 0:
    st.warning("No symbols matched both Trading 212's verified US STOCK list and Alpaca's active tradable US-equity list. No unverified symbols will be shown.")
    st.stop()

# ---------- Persistent session state ----------
if "scan_offset" not in st.session_state:
    st.session_state.scan_offset = 0
if "scan_results" not in st.session_state:
    st.session_state.scan_results = {}
if "watchlist" not in st.session_state:
    st.session_state.watchlist = []
if "last_scan_at" not in st.session_state:
    st.session_state.last_scan_at = None

offset = st.session_state.scan_offset % universe_count
batch = listed.iloc[offset:offset + batch_size]
if len(batch) < batch_size:
    batch = pd.concat([batch, listed.iloc[:batch_size-len(batch)]], ignore_index=True)
batch = batch.drop_duplicates("symbol")
symbols = batch["symbol"].tolist()

# ---------- Market session timing ----------
ny_now = datetime.now(ZoneInfo("America/New_York"))
session_open = ny_now.replace(hour=9, minute=30, second=0, microsecond=0)
session_close = ny_now.replace(hour=16, minute=0, second=0, microsecond=0)
regular_session = ny_now.weekday() < 5 and session_open <= ny_now <= session_close
elapsed = max(1, min(390, int((ny_now-session_open).total_seconds()/60))) if regular_session else 390

# ---------- Scan current batch ----------
try:
    with st.spinner(f"Scanning {len(symbols)} symbols…"):
        snap_payload = api_get(
            f"{DATA_BASE}/v2/stocks/snapshots",
            {"symbols": ",".join(symbols), "feed": "iex"},
            timeout=45,
        )
        snapshots = snap_payload.get("snapshots", snap_payload)

        end_dt = datetime.now(timezone.utc) - timedelta(days=1)
        start_dt = end_dt - timedelta(days=45)
        bars_payload = api_get(
            f"{DATA_BASE}/v2/stocks/bars",
            {
                "symbols": ",".join(symbols),
                "timeframe": "1Day",
                "start": start_dt.isoformat(),
                "end": end_dt.isoformat(),
                "limit": 10000,
                "adjustment": "raw",
                "feed": "iex",
            },
            timeout=45,
        )
        bars_map = bars_payload.get("bars", {})
except Exception as exc:
    st.error("Market-data request failed.")
    st.code(str(exc))
    st.info("Try reducing the batch size or increasing the refresh interval.")
    st.stop()

asset_map = listed.set_index("symbol").to_dict("index")
scan_time = datetime.now(timezone.utc).isoformat()
new_count = 0

for symbol in symbols:
    snap = snapshots.get(symbol)
    if not isinstance(snap, dict):
        continue
    trade = snap.get("latestTrade") or {}
    quote = snap.get("latestQuote") or {}
    daily = snap.get("dailyBar") or {}
    prev = snap.get("prevDailyBar") or {}

    price = trade.get("p")
    if not price:
        bid, ask = quote.get("bp"), quote.get("ap")
        if bid and ask:
            price = (float(bid) + float(ask)) / 2
    if not price or not prev.get("c"):
        continue

    price = float(price)
    prev_close = float(prev["c"])
    if prev_close <= 0:
        continue
    change = (price / prev_close - 1) * 100
    day_volume = float(daily.get("v") or 0)

    daily_bars = bars_map.get(symbol, [])
    vols = [float(b.get("v") or 0) for b in daily_bars[-20:]]
    avg_volume = sum(vols) / len(vols) if vols else 0
    expected = avg_volume * elapsed / 390 if avg_volume and regular_session else avg_volume
    rvol = day_volume / expected if expected else None

    bid, ask = quote.get("bp"), quote.get("ap")
    spread = ((float(ask)-float(bid))/price*100) if bid and ask and float(ask) >= float(bid) else None

    # Score is a transparent heuristic, not a probability or trading instruction.
    # Transparent 100-point heuristic: volume 35, daily momentum 25,
    # spread 20, and short-term trend 20. It is not a probability of profit.
    score = 0
    if rvol is not None:
        score += 35 if rvol >= 3 else 28 if rvol >= 2 else 20 if rvol >= 1.5 else 10 if rvol >= 1.2 else 0
    if change >= 5: score += 25
    elif change >= 2: score += 18
    elif change > 0: score += 8
    if spread is not None:
        score += 20 if spread <= .15 else 12 if spread <= .35 else 4 if spread <= .75 else 0
    closes = [float(b.get("c") or 0) for b in daily_bars if b.get("c")]
    if len(closes) >= 10:
        recent_mean = sum(closes[-5:]) / 5
        prior_mean = sum(closes[-10:-5]) / 5
        if price > recent_mean and recent_mean > prior_mean:
            score += 20
        elif price > recent_mean:
            score += 10
    if change < -2:
        score -= 10
    score = max(0, min(100, score))

    meta = asset_map.get(symbol, {})
    row = {
        "Ticker": symbol,
        "Trading 212 ticker": meta.get("Trading 212 ticker", ""),
        "Company": meta.get("Trading 212 name", meta.get("name", "")),
        "Exchange": meta.get("exchange", "OTHER"),
        "Price ($)": price,
        "Day change (%)": change,
        "Relative volume": rvol,
        "Spread (%)": spread,
        "Score": score,
        "Day volume": int(day_volume),
        "Last scanned": scan_time,
    }
    st.session_state.scan_results[symbol] = row
    new_count += 1

st.session_state.scan_offset = (offset + batch_size) % universe_count
st.session_state.last_scan_at = scan_time

# Keep session result cache bounded and reasonably fresh.
all_rows = list(st.session_state.scan_results.values())
results = pd.DataFrame(all_rows)
if not results.empty:
    results["Last scanned"] = pd.to_datetime(results["Last scanned"], utc=True, errors="coerce")
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=12)
    results = results[results["Last scanned"] >= cutoff].copy()

# Apply user-selected filters to accumulated scan results.
filtered = results.copy()
if not filtered.empty:
    filtered = filtered[
        filtered["Price ($)"].between(min_price, max_price)
        & (filtered["Day change (%)"] >= min_change)
        & (filtered["Score"] >= min_score)
        & (filtered["Relative volume"].isna() | (filtered["Relative volume"] >= min_rvol))
    ]
    if exchange_filter:
        filtered = filtered[filtered["Exchange"].isin(exchange_filter)]
    filtered = filtered.sort_values(["Score", "Relative volume", "Day change (%)"], ascending=False, na_position="last")

# ---------- Dashboard overview ----------
scanned_unique = len(st.session_state.scan_results)
strong_count = int((filtered["Score"] >= 70).sum()) if not filtered.empty else 0
top_score = int(filtered["Score"].max()) if not filtered.empty else 0

m1, m2, m3, m4 = st.columns(4)
m1.metric("US stocks discovered", f"{universe_count:,}")
m2.metric("Unique stocks scanned this session", f"{scanned_unique:,}")
m3.metric("Passing your filters", f"{len(filtered):,}")
m4.metric("Strong watch signals", f"{strong_count:,}")

cycles = math.ceil(universe_count / batch_size)
st.progress(min(1.0, scanned_unique / universe_count), text=f"Session coverage: {scanned_unique:,} of {universe_count:,} symbols scanned at least once")
st.caption(f"Current batch: {offset+1:,}–{min(offset+len(symbols), universe_count):,}. Approximate full rotation: {cycles:,} refreshes ({cycles*refresh_seconds/3600:.1f} hours at the selected interval).")

if not regular_session:
    st.warning("US regular session is closed. Latest prices may be stale and intraday volume comparisons are less meaningful.")

# ---------- Opportunity grids ----------
st.subheader("Market opportunity boards")
if filtered.empty:
    st.info("No accumulated stocks currently meet these filters. More results will appear as the scanner rotates through the universe. Try lowering the minimum score or relative volume.")
else:
    top = filtered.head(12).copy()
    cols = st.columns(3)
    for i, (_, row) in enumerate(top.iterrows()):
        with cols[i % 3]:
            st.metric(
                f"{row['Ticker']} · {row['Exchange']}",
                f"${row['Price ($)']:.2f}",
                f"{row['Day change (%)']:+.2f}%",
            )
            st.caption(f"Score {int(row['Score'])}/100 · RVOL {row['Relative volume']:.2f}x" if pd.notna(row["Relative volume"]) else f"Score {int(row['Score'])}/100 · RVOL unavailable")

# ---------- Full results table ----------
st.subheader("Scanned stocks — sortable results")
st.caption("Every row has passed the Trading 212 STOCK/USD directory check and the Alpaca active/tradable US-equity check. Results still accumulate in rotating batches; this is not a simultaneous scan of every eligible stock.")
if filtered.empty:
    st.write("No matching stocks yet.")
else:
    table_cols = ["Ticker", "Trading 212 ticker", "Company", "Exchange", "Price ($)", "Day change (%)", "Relative volume", "Spread (%)", "Score", "Day volume", "Last scanned"]
    st.dataframe(
        filtered[table_cols],
        use_container_width=True,
        hide_index=True,
        height=420,
        column_config={
            "Price ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Day change (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Relative volume": st.column_config.NumberColumn(format="%.2fx"),
            "Spread (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
            "Day volume": st.column_config.NumberColumn(format="localized"),
            "Last scanned": st.column_config.DatetimeColumn(format="HH:mm:ss"),
        }
    )

# ---------- Charts ----------
st.subheader("Stock deep dive")
if not results.empty:
    available_symbols = sorted(results["Ticker"].dropna().unique().tolist())
else:
    available_symbols = []

if available_symbols:
    default_symbol = filtered.iloc[0]["Ticker"] if not filtered.empty else available_symbols[0]
    selected_symbol = st.selectbox(
        "Select a scanned stock to analyse",
        available_symbols,
        index=available_symbols.index(default_symbol) if default_symbol in available_symbols else 0,
    )
    selected_row = results[results["Ticker"] == selected_symbol].iloc[-1]

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Last price", f"${selected_row['Price ($)']:.2f}")
    p2.metric("Daily move", f"{selected_row['Day change (%)']:+.2f}%")
    p3.metric("Relative volume", f"{selected_row['Relative volume']:.2f}x" if pd.notna(selected_row["Relative volume"]) else "—")
    p4.metric("Signal score", f"{int(selected_row['Score'])}/100")

    try:
        with st.spinner(f"Loading price chart for {selected_symbol}…"):
            chart_end = datetime.now(timezone.utc)
            chart_start = chart_end - timedelta(days=5)
            chart_payload = api_get(
                f"{DATA_BASE}/v2/stocks/{selected_symbol}/bars",
                {
                    "timeframe": "5Min",
                    "start": chart_start.isoformat(),
                    "end": chart_end.isoformat(),
                    "limit": 1000,
                    "adjustment": "raw",
                    "feed": "iex",
                },
                timeout=30,
            )
            chart_bars = chart_payload.get("bars", [])
        if chart_bars:
            chart_df = pd.DataFrame(chart_bars)
            chart_df["time"] = pd.to_datetime(chart_df["t"], utc=True).dt.tz_convert("America/New_York")
            chart_df = chart_df.set_index("time").sort_index()
            price_chart = chart_df[["c"]].rename(columns={"c": "Price ($)"})
            volume_chart = chart_df[["v"]].rename(columns={"v": "Volume"})
            st.markdown("**5-minute price chart (IEX feed)**")
            st.line_chart(price_chart, use_container_width=True)
            st.markdown("**Trading volume**")
            st.bar_chart(volume_chart, use_container_width=True)
        else:
            st.info("No 5-minute IEX bars returned for this symbol in the selected period.")
    except Exception as exc:
        st.warning("Could not load the selected stock chart.")
        st.caption(str(exc))

    if st.button(f"Add {selected_symbol} to my watchlist"):
        if selected_symbol not in st.session_state.watchlist:
            st.session_state.watchlist.append(selected_symbol)
        st.success(f"{selected_symbol} added to your session watchlist.")
else:
    st.info("Select a stock after at least one batch has returned valid snapshots.")

# ---------- Watchlist ----------
st.subheader("My watchlist")
if st.session_state.watchlist:
    watch_df = results[results["Ticker"].isin(st.session_state.watchlist)].copy() if not results.empty else pd.DataFrame()
    if not watch_df.empty:
        st.dataframe(watch_df[["Ticker", "Price ($)", "Day change (%)", "Relative volume", "Score"]], use_container_width=True, hide_index=True)
    else:
        st.write(", ".join(st.session_state.watchlist))
    remove_symbol = st.selectbox("Remove a watchlist symbol", ["—"] + st.session_state.watchlist)
    if remove_symbol != "—" and st.button("Remove selected symbol"):
        st.session_state.watchlist.remove(remove_symbol)
        st.rerun()
else:
    st.caption("Use the stock deep dive above to add interesting tickers.")

# ---------- Coverage and limitations ----------
with st.expander("Coverage and scoring limitations"):
    st.markdown("""
    - This version discovers **US equities** only. UK and other global exchanges are not yet included.
    - Free Alpaca Basic data is IEX-only, not the consolidated SIP feed.
    - The scanner rotates through batches; it does not monitor every symbol simultaneously.
    - Session results accumulate as batches are scanned, but are held in Streamlit session memory and can reset if the app restarts.
    - Relative volume is an estimate based on IEX daily volume versus recent IEX daily bars.
    - The score is a 100-point heuristic (volume 35, daily momentum 25, spread 20, short-term trend 20), not a probability of profit or a buy/sell recommendation.
    - Trading 212 eligibility comes from its official instrument metadata endpoint (or a user-supplied CSV from that directory), not Alpaca's tradable flag. Only type=STOCK, currencyCode=USD and *_US_EQ identifiers are accepted.
    - The scanner also intersects that list with Alpaca's active/tradable US-equity assets so it can obtain market data. A match does not guarantee the instrument remains orderable at every moment; confirm price, spread and trading status in Trading 212 before acting.
    - No trades are placed automatically.
    """)

st.caption(f"Last batch completed: {datetime.now().strftime('%H:%M:%S')} UK time · Refresh interval: {refresh_seconds}s · Verified universe: Trading 212 STOCK/USD ∩ Alpaca active tradable US equities")
st_autorefresh(interval=refresh_seconds * 1000, key="dashboard_refresh")