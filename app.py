import math
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# Parkes Stock Scanner — market-wide US discovery (Alpaca Basic/IEX)
# Uses Alpaca REST endpoints directly to avoid SDK method-version mismatches.

st.set_page_config(page_title="Parkes Stock Scanner", page_icon="📈", layout="wide")

st.markdown("""
<style>
.stApp {background:#0b1220;}
[data-testid="stMetric"] {background:#111c2e;padding:12px;border:1px solid #24334a;border-radius:12px;}
.small-note {color:#9caec4;font-size:.88rem;}
</style>
""", unsafe_allow_html=True)

st.title("📈 Parkes Stock Scanner")
st.caption("Market-wide US stock discovery • Alpaca Basic/IEX feed • Research signals only")

with st.sidebar:
    st.header("Scanner settings")
    refresh_seconds = st.select_slider("Refresh interval", options=[60, 90, 120, 180, 300], value=120)
    min_price, max_price = st.slider("Share price range (USD)", 0.01, 500.0, (0.50, 50.0), step=0.50)
    min_daily_change = st.slider("Minimum daily change (%)", -20.0, 20.0, -5.0, step=0.5)
    min_rvol = st.slider("Minimum relative volume", 0.0, 10.0, 0.5, step=0.1)
    batch_size = st.select_slider("Symbols checked per refresh", options=[50, 100, 150, 200], value=100)
    st.divider()
    include_otc = st.checkbox("Show OTC symbols in discovery list", value=True)
    st.caption("OTC names can be discovered, but Alpaca says OTC market data requires a special broker-partner subscription. They are not included in price scanning on this free plan.")
    st.divider()
    st.caption("Free Basic market data: IEX only, not the consolidated US market.")

api_key = st.secrets.get("ALPACA_API_KEY", "")
secret_key = st.secrets.get("ALPACA_SECRET_KEY", "")

if not api_key or not secret_key:
    st.error("Alpaca API credentials are missing. Add them under Streamlit → Manage app → Settings → Secrets.")
    st.code('ALPACA_API_KEY = "your_key"\nALPACA_SECRET_KEY = "your_secret"', language="toml")
    st.stop()

HEADERS = {"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret_key}
TRADING_BASE = "https://paper-api.alpaca.markets"
DATA_BASE = "https://data.alpaca.markets"

def alpaca_get(url, params=None, timeout=30):
    response = requests.get(url, headers=HEADERS, params=params, timeout=timeout)
    if response.status_code == 429:
        raise RuntimeError("Alpaca rate limit reached (HTTP 429). Increase refresh interval and try again.")
    if response.status_code >= 400:
        detail = response.text[:500]
        raise RuntimeError(f"Alpaca returned HTTP {response.status_code}: {detail}")
    return response.json()

@st.cache_data(ttl=86400, show_spinner=False)
def load_assets(key, secret):
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    response = requests.get(
        f"{TRADING_BASE}/v2/assets",
        headers=headers,
        params={"status": "active", "asset_class": "us_equity"},
        timeout=45,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Asset-list request failed (HTTP {response.status_code}): {response.text[:400]}")
    data = response.json()
    frame = pd.DataFrame([{
        "symbol": x.get("symbol", ""),
        "name": x.get("name", ""),
        "exchange": x.get("exchange", ""),
        "tradable": bool(x.get("tradable", False)),
        "status": x.get("status", ""),
        "asset_class": x.get("class", ""),
    } for x in data if x.get("symbol")])
    frame = frame.drop_duplicates("symbol")
    return frame

try:
    with st.spinner("Discovering active US equity symbols from Alpaca…"):
        assets = load_assets(api_key, secret_key)
except Exception as exc:
    st.error("Could not retrieve the Alpaca asset universe.")
    st.code(str(exc))
    st.stop()

# Separate OTC names: Alpaca documents that OTC data needs a special broker-partner subscription.
otc_assets = assets[assets["exchange"].str.upper().eq("OTC")].copy()
listed_assets = assets[~assets["exchange"].str.upper().eq("OTC")].copy()
scan_assets = listed_assets[listed_assets["tradable"]].copy()
scan_assets = scan_assets.sort_values("symbol").reset_index(drop=True)

if "scan_offset" not in st.session_state:
    st.session_state.scan_offset = 0
if "price_history" not in st.session_state:
    st.session_state.price_history = {}

universe_size = len(scan_assets)
if universe_size == 0:
    st.warning("Alpaca returned no active tradable non-OTC US equities.")
    st.stop()

offset = st.session_state.scan_offset % universe_size
end = min(offset + batch_size, universe_size)
batch = scan_assets.iloc[offset:end].copy()
if len(batch) < batch_size and offset + batch_size > universe_size:
    remainder = batch_size - len(batch)
    batch = pd.concat([batch, scan_assets.iloc[:remainder]], ignore_index=True)
symbols = batch["symbol"].drop_duplicates().tolist()

ny_now = datetime.now(ZoneInfo("America/New_York"))
market_open = ny_now.replace(hour=9, minute=30, second=0, microsecond=0)
market_close = ny_now.replace(hour=16, minute=0, second=0, microsecond=0)
regular_session = ny_now.weekday() < 5 and market_open <= ny_now <= market_close
elapsed_minutes = max(1, min(390, int((ny_now - market_open).total_seconds() / 60))) if regular_session else 390

try:
    with st.spinner(f"Scanning batch of {len(symbols)} symbols…"):
        snapshots_json = alpaca_get(
            f"{DATA_BASE}/v2/stocks/snapshots",
            params={"symbols": ",".join(symbols), "feed": "iex"},
            timeout=45,
        )
        # Request recent daily bars for the same batch to estimate relative volume.
        end_dt = datetime.now(timezone.utc) - timedelta(days=1)
        start_dt = end_dt - timedelta(days=45)
        bars_json = alpaca_get(
            f"{DATA_BASE}/v2/stocks/bars",
            params={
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
except Exception as exc:
    st.error("Market-data request failed. The free feed has request limits and only IEX coverage.")
    st.code(str(exc))
    st.info("Try a smaller batch or a longer refresh interval. Your app will keep the discovered symbol universe.")
    st.stop()

snapshots = snapshots_json.get("snapshots", snapshots_json)
bars_by_symbol = bars_json.get("bars", {})
asset_lookup = scan_assets.set_index("symbol").to_dict("index")

rows = []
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
    previous_close = float(prev["c"])
    day_change = (price - previous_close) / previous_close * 100 if previous_close else None
    day_volume = float(daily.get("v") or 0)

    historical = bars_by_symbol.get(symbol, [])
    prior_volumes = [float(x.get("v", 0)) for x in historical[-20:] if x.get("v") is not None]
    avg_volume = sum(prior_volumes) / len(prior_volumes) if prior_volumes else 0
    expected_volume = avg_volume * elapsed_minutes / 390 if avg_volume and regular_session else avg_volume
    rvol = day_volume / expected_volume if expected_volume else None

    bid, ask = quote.get("bp"), quote.get("ap")
    spread = ((float(ask) - float(bid)) / price * 100) if bid and ask and float(ask) >= float(bid) else None

    history = st.session_state.price_history.setdefault(symbol, [])
    now_ts = time.time()
    history.append((now_ts, price))
    history[:] = [(t, p) for t, p in history if now_ts - t <= 900]
    earlier = next(((t, p) for t, p in history if now_ts - t >= 240), None)
    momentum = ((price - earlier[1]) / earlier[1] * 100) if earlier and earlier[1] else None

    score = 0
    if rvol is not None and rvol >= 3: score += 30
    elif rvol is not None and rvol >= 2: score += 22
    elif rvol is not None and rvol >= 1.5: score += 14
    elif rvol is not None and rvol >= 1.2: score += 7
    if momentum is not None and momentum >= 0.75: score += 25
    elif momentum is not None and momentum > 0: score += 15
    if day_change is not None and day_change >= 5: score += 20
    elif day_change is not None and day_change >= 2: score += 12
    elif day_change is not None and day_change > 0: score += 5
    if spread is not None and spread <= 0.15: score += 15
    elif spread is not None and spread <= 0.35: score += 8
    if momentum is not None and momentum < -0.5: score -= 15
    score = max(0, min(100, score))

    signal = "Strong momentum watch" if score >= 70 else "Developing" if score >= 50 else "Watch"
    meta = asset_lookup.get(symbol, {})
    rows.append({
        "Ticker": symbol,
        "Company": meta.get("name", ""),
        "Exchange": meta.get("exchange", ""),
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
if not df.empty:
    df = df[(df["Price ($)"] >= min_price) & (df["Price ($)"] <= max_price)]
    df = df[df["Day change (%)"] >= min_daily_change]
    df = df[(df["Relative volume"].isna()) | (df["Relative volume"] >= min_rvol)]
    df = df.sort_values(["Score / 100", "Relative volume"], ascending=False, na_position="last")

# Advance to next batch for the next scheduled refresh.
st.session_state.scan_offset = (offset + batch_size) % universe_size
scanned_total = min(universe_size, st.session_state.get("scanned_count", 0) + len(symbols))
st.session_state.scanned_count = scanned_total

c1, c2, c3, c4 = st.columns(4)
c1.metric("US symbols discovered", f"{universe_size:,}")
c2.metric("Symbols checked this cycle", f"{len(symbols):,}")
c3.metric("Passing filters this batch", f"{len(df):,}")
c4.metric("OTC symbols discovered", f"{len(otc_assets):,}")

progress = min(1.0, len(symbols) / max(1, universe_size))
st.progress(progress, text=f"Batch {offset + 1:,}–{min(offset + len(symbols), universe_size):,} of {universe_size:,} in this rotating scan")
estimated_cycles = math.ceil(universe_size / batch_size)
st.caption(
    f"Estimated full-universe cycle: {estimated_cycles:,} refreshes × {refresh_seconds}s "
    f"(about {estimated_cycles * refresh_seconds / 3600:.1f} hours). "
    f"Last checked: {datetime.now().strftime('%H:%M:%S')} UK time."
)

if not regular_session:
    st.warning("US regular market session is closed. Prices may be stale; intraday relative-volume comparisons are not meaningful outside regular hours.")

st.subheader("Best matches from the latest batch")
if df.empty:
    st.info("No stocks in this batch meet the current filters. The scanner will move to another batch on the next refresh.")
else:
    display = df.copy()
    for col in ["Price ($)", "Day change (%)", "Relative volume", "Observed momentum (%)", "Spread (%)"]:
        display[col] = display[col].map(lambda x: "—" if pd.isna(x) else f"{x:,.2f}")
    st.dataframe(display, use_container_width=True, hide_index=True)

st.subheader("OTC discovery")
if include_otc:
    st.caption(f"Found {len(otc_assets):,} active OTC-classified assets in Alpaca's asset directory. Market prices/quotes are not requested because Alpaca documents OTC data as requiring a special broker-partner subscription.")
    if not otc_assets.empty:
        st.dataframe(otc_assets[["symbol", "name", "exchange", "tradable"]].head(100), use_container_width=True, hide_index=True)
        if len(otc_assets) > 100:
            st.caption("Showing first 100 OTC directory entries only.")
else:
    st.caption("OTC directory display is switched off.")

st.subheader("Important coverage limits")
st.markdown("""
- **This is US-first, not global:** the Alpaca Trading API asset directory used here is for US equities. UK and other global exchanges are not included in this version.
- **OTC is discovery-only:** Alpaca's documentation says OTC market data requires a special subscription available only to broker partners; OTC tickers are listed separately but not price-scanned here.
- **Free Basic data is IEX-only:** it is not the full consolidated US market and can miss trades/volume occurring on other exchanges.
- **Rotating batches:** the free plan is not suitable for true simultaneous live monitoring of every listed symbol. This app checks a batch on each refresh and cycles through the universe over time.
- **Trading 212 availability is not verified:** an Alpaca symbol is not necessarily tradable on Trading 212. Check each instrument in Trading 212 before acting.
- Scores are heuristic research flags, not probabilities or buy/sell instructions. No trades are placed.
""")

st_autorefresh(interval=refresh_seconds * 1000, key="marketwide_refresh")