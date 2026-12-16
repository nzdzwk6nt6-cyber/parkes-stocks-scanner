from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

# Parkes Stock Scanner 2.0
# Research-only scanner. It does not place trades.

st.set_page_config(page_title="Parkes Stock Scanner 2.0", page_icon="📈", layout="wide")
st.markdown("""
<style>
.stApp {background:#0b1220;}
[data-testid="stMetric"] {background:#111c2e;padding:12px;border:1px solid #24334a;border-radius:12px;}
div[data-testid="stDataFrame"] {border:1px solid #24334a;border-radius:10px;}
.small-note {color:#9caec4;font-size:.88rem;}
</style>
""", unsafe_allow_html=True)

st.title("📈 Parkes Stock Scanner 2.0")
st.caption("Fast US momentum opportunities · Trading 212 instrument verification · $1–$20 · Research signals only")

ALPACA_DATA = "https://data.alpaca.markets"
T212_BASE = "https://live.trading212.com/api/v0"
NY = ZoneInfo("America/New_York")
UTC = timezone.utc

# ---------- Credentials ----------
api_key = st.secrets.get("ALPACA_API_KEY", "")
secret_key = st.secrets.get("ALPACA_SECRET_KEY", "")
t212_key = st.secrets.get("TRADING212_API_KEY", "")
t212_secret = st.secrets.get("TRADING212_API_SECRET", "")

with st.sidebar:
    st.header("Scanner settings")
    batch_size = st.select_slider("Symbols per market-data batch", options=[100, 150, 200, 250], value=200)
    workers = st.select_slider("Parallel batches", options=[1, 2, 3, 4], value=3)
    st.divider()
    st.subheader("Opportunity filters")
    min_rvol = st.slider("Minimum relative volume", 1.0, 5.0, 1.5, 0.1)
    min_avg_volume = st.select_slider("Minimum average daily volume", options=[100_000, 250_000, 500_000, 750_000, 1_000_000], value=500_000, format_func=lambda x: f"{x:,}")
    max_spread = st.slider("Maximum bid/ask spread (%)", 0.1, 2.0, 1.0, 0.1)
    min_day_move = st.slider("Minimum daily move (%)", 0.0, 5.0, 0.5, 0.1)
    max_day_move = st.slider("Maximum daily move (%)", 5.0, 30.0, 12.0, 0.5)
    max_data_age = st.select_slider("Maximum quote/trade age (minutes)", options=[1, 2, 3, 5, 10], value=5)
    st.divider()
    st.caption("Price is fixed at $1–$20. Only Trading 212 STOCK/USD instruments with a *_US_EQ identifier enter the universe.")

if not api_key or not secret_key:
    st.error("Alpaca credentials are missing. Add ALPACA_API_KEY and ALPACA_SECRET_KEY in Streamlit → Manage app → Settings → Secrets.")
    st.stop()

HEADERS = {"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret_key}


def request_json(url: str, params=None, auth=None, headers=None, attempts=4):
    last_error = None
    for attempt in range(attempts):
        try:
            response = requests.get(url, params=params, auth=auth, headers=headers, timeout=40)
            if response.status_code == 429 or response.status_code >= 500:
                wait = min(8, 1.5 ** attempt)
                time.sleep(wait)
                last_error = RuntimeError(f"HTTP {response.status_code}: {response.text[:250]}")
                continue
            if response.status_code >= 400:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:350]}")
            return response.json()
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(min(8, 1.5 ** attempt))
    raise RuntimeError(str(last_error or "Request failed"))


@st.cache_data(ttl=600, show_spinner=False)
def load_t212_directory(key: str, secret: str):
    data = request_json(f"{T212_BASE}/equity/metadata/instruments", auth=(key, secret))
    if not isinstance(data, list):
        raise RuntimeError("Trading 212 returned an unexpected instrument-directory format.")
    return pd.DataFrame(data)


def verified_universe():
    if t212_key and t212_secret:
        raw = load_t212_directory(t212_key, t212_secret)
        source = "Trading 212 live instrument directory (10-minute cache)"
    else:
        upload = st.file_uploader(
            "Upload Trading 212's official instrument-list CSV",
            type=["csv"],
            help="Required columns: ticker, type, currencyCode. Use the instrument directory export, not a manually typed watchlist.",
        )
        if upload is None:
            st.warning("The scanner is paused until Trading 212 availability can be verified. Add read-only Trading 212 API credentials in Streamlit Secrets, or upload the official instrument CSV.")
            st.code('TRADING212_API_KEY = "your_read_only_key"\nTRADING212_API_SECRET = "your_read_only_secret"', language="toml")
            st.stop()
        raw = pd.read_csv(upload)
        source = "Uploaded Trading 212 instrument CSV (verification snapshot)"

    required = {"ticker", "type", "currencyCode"}
    missing = required - set(raw.columns)
    if missing:
        st.error("Trading 212 directory is missing required columns: " + ", ".join(sorted(missing)))
        st.stop()
    frame = raw.copy()
    for col in required:
        frame[col] = frame[col].astype(str).str.strip().str.upper()
    frame = frame[
        frame["type"].eq("STOCK")
        & frame["currencyCode"].eq("USD")
        & frame["ticker"].str.endswith("_US_EQ")
    ].copy()
    frame["Symbol"] = frame["ticker"].str.removesuffix("_US_EQ")
    frame = frame[frame["Symbol"].str.match(r"^[A-Z0-9.\-]+$")]
    frame = frame.drop_duplicates("Symbol").sort_values("Symbol").reset_index(drop=True)
    if frame.empty:
        st.error("No US-dollar STOCK instruments with *_US_EQ identifiers were found. No guessed tickers will be added.")
        st.stop()
    return frame, source


try:
    with st.spinner("Verifying the eligible Trading 212 universe…"):
        universe, verification_source = verified_universe()
except Exception as exc:
    st.error("Trading 212 instrument verification failed. Scanner paused safely.")
    st.code(str(exc))
    st.stop()

st.success(f"Verified universe loaded: {len(universe):,} Trading 212 US STOCK instruments")
st.caption(f"Eligibility source: {verification_source}. This verifies the instrument directory, not live order acceptance; always confirm the instrument in Trading 212 before trading.")

# ---------- Market state ----------
now_ny = datetime.now(NY)
market_open = now_ny.replace(hour=9, minute=30, second=0, microsecond=0)
market_close = now_ny.replace(hour=16, minute=0, second=0, microsecond=0)
regular_session = now_ny.weekday() < 5 and market_open <= now_ny <= market_close
elapsed_minutes = max(1, min(390, int((now_ny - market_open).total_seconds() / 60))) if regular_session else 390


def chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def fetch_batch(symbols, batch_id):
    joined = ",".join(symbols)
    snapshots = request_json(
        f"{ALPACA_DATA}/v2/stocks/snapshots",
        params={"symbols": joined, "feed": "iex"}, headers=HEADERS,
    )
    snapshots = snapshots.get("snapshots", snapshots)

    end = datetime.now(UTC)
    start = end - timedelta(days=35)
    daily = request_json(
        f"{ALPACA_DATA}/v2/stocks/bars",
        params={"symbols": joined, "timeframe": "1Day", "start": start.isoformat(), "end": end.isoformat(), "limit": 10000, "adjustment": "raw", "feed": "iex"},
        headers=HEADERS,
    ).get("bars", {})

    intraday_start = end - timedelta(minutes=45)
    intraday = request_json(
        f"{ALPACA_DATA}/v2/stocks/bars",
        params={"symbols": joined, "timeframe": "1Min", "start": intraday_start.isoformat(), "end": end.isoformat(), "limit": 10000, "adjustment": "raw", "feed": "iex"},
        headers=HEADERS,
    ).get("bars", {})
    return batch_id, snapshots, daily, intraday


def parse_time(value):
    if not value:
        return None
    try:
        dt = pd.Timestamp(value)
        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        return dt.to_pydatetime().astimezone(UTC)
    except Exception:
        return None


def build_row(symbol, snap, daily_bars, minute_bars, t212_meta):
    if not isinstance(snap, dict):
        return None, "No snapshot returned"
    trade = snap.get("latestTrade") or {}
    quote = snap.get("latestQuote") or {}
    day = snap.get("dailyBar") or {}
    prev = snap.get("prevDailyBar") or {}
    price = trade.get("p")
    if price is None and quote.get("bp") and quote.get("ap"):
        price = (float(quote["bp"]) + float(quote["ap"])) / 2
    if price is None or not prev.get("c"):
        return None, "No usable price/previous close"
    price = float(price)
    if not 1.0 <= price <= 20.0:
        return None, "Outside $1–$20 price range"
    previous_close = float(prev["c"])
    if previous_close <= 0:
        return None, "Invalid previous close"
    day_change = (price / previous_close - 1) * 100
    if day_change < min_day_move or day_change > max_day_move:
        return None, "Daily move outside momentum window"

    trade_time = parse_time(trade.get("t"))
    quote_time = parse_time(quote.get("t"))
    newest_time = max([x for x in [trade_time, quote_time] if x is not None], default=None)
    if newest_time is None:
        return None, "Missing quote/trade timestamp"
    age_minutes = max(0.0, (datetime.now(UTC) - newest_time).total_seconds() / 60)
    if regular_session and age_minutes > max_data_age:
        return None, "Stale market data"

    bid, ask = quote.get("bp"), quote.get("ap")
    if not bid or not ask or float(ask) < float(bid) or price <= 0:
        return None, "No valid two-sided quote"
    spread = (float(ask) - float(bid)) / price * 100
    if spread > max_spread:
        return None, "Spread too wide"

    volumes = [float(x.get("v") or 0) for x in daily_bars if x.get("v") is not None]
    # Exclude today's partial bar when the API includes it; use the most recent 20 completed sessions.
    avg_volume = sum(volumes[-21:-1]) / len(volumes[-21:-1]) if len(volumes) > 1 else 0
    if avg_volume < min_avg_volume:
        return None, "Average daily volume too low"
    day_volume = float(day.get("v") or 0)
    expected_volume = avg_volume * elapsed_minutes / 390 if regular_session else avg_volume
    rvol = day_volume / expected_volume if expected_volume > 0 else 0
    if rvol < min_rvol:
        return None, "Relative volume too low"

    bars = sorted(minute_bars, key=lambda x: x.get("t", ""))
    closes = [float(x.get("c") or 0) for x in bars if x.get("c")]
    if len(closes) < 6:
        return None, "Insufficient recent 1-minute bars"
    five_min_change = (closes[-1] / closes[-6] - 1) * 100 if closes[-6] else 0
    ten_min_change = (closes[-1] / closes[-11] - 1) * 100 if len(closes) >= 11 and closes[-11] else None
    if five_min_change <= 0:
        return None, "5-minute momentum not positive"
    if ten_min_change is not None and ten_min_change < -0.25:
        return None, "10-minute trend is weakening"

    # Transparent 100-point ranking: activity, trend, spread, liquidity and freshness.
    score = 0
    score += 30 if rvol >= 3 else 24 if rvol >= 2 else 18 if rvol >= 1.5 else 0
    score += 25 if five_min_change >= 1.0 else 20 if five_min_change >= 0.5 else 14 if five_min_change > 0 else 0
    score += 15 if day_change >= 2 else 10 if day_change >= 1 else 5
    score += 15 if spread <= 0.25 else 10 if spread <= 0.5 else 5
    score += 10 if avg_volume >= 1_000_000 else 7 if avg_volume >= 500_000 else 0
    score += 5 if age_minutes <= 1 else 3 if age_minutes <= 3 else 0

    row = {
        "Ticker": symbol,
        "Trading 212 instrument": t212_meta.get("ticker", f"{symbol}_US_EQ"),
        "Company": t212_meta.get("name", ""),
        "Price ($)": price,
        "Day change (%)": day_change,
        "5m change (%)": five_min_change,
        "10m change (%)": ten_min_change,
        "Relative volume": rvol,
        "Average daily volume": int(avg_volume),
        "Spread (%)": spread,
        "Signal score": score,
        "Data age (min)": age_minutes,
        "Last price timestamp (UTC)": newest_time.isoformat(),
        "Last scanned (UTC)": datetime.now(UTC).isoformat(),
    }
    return row, None

# ---------- Scan execution ----------
if "scan_results" not in st.session_state:
    st.session_state.scan_results = pd.DataFrame()
if "scan_completed_at" not in st.session_state:
    st.session_state.scan_completed_at = None
if "scan_errors" not in st.session_state:
    st.session_state.scan_errors = []

col_a, col_b, col_c = st.columns([1.2, 1, 1])
with col_a:
    run_scan = st.button("🔍 Scan entire verified universe", type="primary", use_container_width=True)
with col_b:
    clear_scan = st.button("Clear previous results", use_container_width=True)
with col_c:
    st.metric("Eligible Trading 212 stocks", f"{len(universe):,}")

if clear_scan:
    st.session_state.scan_results = pd.DataFrame()
    st.session_state.scan_completed_at = None
    st.session_state.scan_errors = []
    st.rerun()

if run_scan and not regular_session:
    st.warning("Full opportunity scans are limited to US regular market hours (09:30–16:00 New York time) so stale after-hours snapshots are not presented as live signals. Run the scan during the next regular session.")

if run_scan and regular_session:
    symbol_meta = universe.set_index("Symbol").to_dict("index")
    symbol_list = universe["Symbol"].tolist()
    batches = list(chunks(symbol_list, batch_size))
    progress = st.progress(0.0, text=f"Starting full scan: 0 / {len(symbol_list):,} symbols submitted")
    status = st.empty()
    accepted = []
    rejected = 0
    errors = []
    completed_symbols = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_batch, batch, i): (i, batch) for i, batch in enumerate(batches)}
        for future in as_completed(futures):
            batch_id, batch_symbols = futures[future]
            try:
                _, snapshots, daily_map, minute_map = future.result()
                for symbol in batch_symbols:
                    row, reason = build_row(
                        symbol,
                        snapshots.get(symbol),
                        daily_map.get(symbol, []),
                        minute_map.get(symbol, []),
                        symbol_meta.get(symbol, {}),
                    )
                    if row:
                        accepted.append(row)
                    else:
                        rejected += 1
            except Exception as exc:
                errors.append(f"Batch {batch_id + 1}: {exc}")
            completed_symbols += len(batch_symbols)
            progress.progress(min(1.0, completed_symbols / max(1, len(symbol_list))), text=f"Scanned {completed_symbols:,} / {len(symbol_list):,} symbols")
            status.caption(f"Batches completed: {min(len(batches), math.ceil(completed_symbols / batch_size)):,}/{len(batches):,} · Passing filters so far: {len(accepted):,} · Excluded: {rejected:,}")
    results = pd.DataFrame(accepted)
    if not results.empty:
        results = results.sort_values(["Signal score", "Relative volume", "5m change (%)"], ascending=False).reset_index(drop=True)
    st.session_state.scan_results = results
    st.session_state.scan_completed_at = datetime.now(UTC).isoformat()
    st.session_state.scan_errors = errors
    if errors:
        st.warning(f"Scan finished with {len(errors)} batch error(s). Results are partial; do not treat the scan as complete.")
    else:
        st.success(f"Full scan complete. {len(results):,} stocks passed all filters from {len(symbol_list):,} verified instruments.")

# ---------- Results ----------
results = st.session_state.scan_results
scan_is_fresh = False
if st.session_state.scan_completed_at:
    completed_utc = pd.Timestamp(st.session_state.scan_completed_at)
    scan_is_fresh = (pd.Timestamp.now(tz="UTC") - completed_utc).total_seconds() <= 900
    if not scan_is_fresh:
        results = pd.DataFrame()
        st.warning("The previous scan is more than 15 minutes old. Its results have been withheld from the live opportunity board; run a fresh scan during market hours.")
if st.session_state.scan_completed_at:
    finished = pd.Timestamp(st.session_state.scan_completed_at).tz_convert("Europe/London")
    st.caption(f"Last full scan completed: {finished.strftime('%d %b %Y %H:%M:%S')} UK time · Market-data feed: Alpaca IEX · Universe verification: {verification_source}")

if st.session_state.scan_errors:
    with st.expander("Batch errors — scan coverage is incomplete"):
        for error in st.session_state.scan_errors:
            st.write("• " + error)

if not regular_session:
    st.warning("US regular trading session is currently closed. Intraday momentum and relative-volume signals are not considered live; run the scan during the US regular session for actionable fresh data.")

if not results.empty:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Stocks passing filters", f"{len(results):,}")
    m2.metric("Strong signals (80+)", f"{int((results['Signal score'] >= 80).sum()):,}")
    m3.metric("Median relative volume", f"{results['Relative volume'].median():.2f}x")
    m4.metric("Median spread", f"{results['Spread (%)'].median():.2f}%")
    st.subheader("All stocks passing the filters")
    st.caption("This table shows every qualifying result, not only the highest-ranked few. Ranking is a sorting aid, not a probability of profit or a buy/sell instruction.")
    display_cols = ["Ticker", "Trading 212 instrument", "Company", "Price ($)", "Day change (%)", "5m change (%)", "10m change (%)", "Relative volume", "Average daily volume", "Spread (%)", "Signal score", "Data age (min)", "Last price timestamp (UTC)"]
    st.dataframe(
        results[display_cols], use_container_width=True, hide_index=True, height=620,
        column_config={
            "Price ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Day change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "5m change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "10m change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "Relative volume": st.column_config.NumberColumn(format="%.2fx"),
            "Average daily volume": st.column_config.NumberColumn(format="localized"),
            "Spread (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Signal score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
            "Data age (min)": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    csv = results.to_csv(index=False).encode("utf-8")
    st.download_button("Download all passing stocks (CSV)", csv, file_name="parkes_scanner_results.csv", mime="text/csv")
else:
    st.info("No full scan results yet, or no stocks passed every filter. Run a full scan during US regular market hours. The scanner will not pad the results with weak or unverified tickers.")

with st.expander("How the scanner selects stocks and what the data means"):
    st.markdown("""
    **Eligibility**
    - Trading 212's own instrument directory is the source of instrument eligibility.
    - Only `type=STOCK`, `currencyCode=USD`, and identifiers ending `_US_EQ` are included.
    - ETFs, funds, CFDs, warrants, OTC listings and guessed symbols are not included.
    - Alpaca is used only as the market-data source; an Alpaca tradable flag is not used to claim Trading 212 availability.

    **Opportunity filters (all must pass)**
    - Last price between **$1 and $20**.
    - Average daily volume at least the selected threshold (default 500,000 shares).
    - Relative volume at least the selected threshold (default 1.5x), estimated from current session volume versus the average of the previous 20 sessions, adjusted for elapsed regular-session time.
    - Bid/ask spread no wider than the selected threshold (default 1%).
    - Daily move between +0.5% and +12% by default, avoiding flat stocks and heavily extended movers.
    - Positive 5-minute momentum from 1-minute bars; 10-minute trend must not be materially weakening when enough bars are available.
    - Quote/trade timestamp must be recent during regular market hours.

    **Coverage and limitations**
    - The scan runs across the entire verified universe in batches in one scan run; batch errors are reported and make the scan explicitly partial.
    - Free Alpaca Basic data is IEX-only, not the consolidated SIP feed. Volume and prices can differ from consolidated market data and Trading 212.
    - Trading 212 directory presence does not guarantee an order will be accepted at the exact moment of trading. Confirm the instrument and live quote in Trading 212.
    - This is a research scanner, not investment advice. Scores are heuristic rankings, not probabilities. It never places trades.
    """)

st.caption("Parkes Stock Scanner 2.0 · No automatic orders · Verify live price, spread and availability in Trading 212 before acting.")
