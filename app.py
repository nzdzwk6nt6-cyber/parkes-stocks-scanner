import os
from datetime import datetime, timedelta, timezone
from requests.auth import HTTPBasicAuth

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="Parkes Stock Scanner", page_icon="📈", layout="wide")
st.title("📈 Parkes Stock Scanner")
st.caption("Trading 212 verified instruments · Alpaca IEX market data · Research only")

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
        raise RuntimeError("Add TRADING212_API_KEY and TRADING212_API_SECRET, or upload a CSV.")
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
    r = requests.get(url, params={"status":"active","asset_class":"us_equity"},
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

def fetch_bars(symbols, timeframe, start, end, limit=1000):
    if not symbols:
        return {}
    params = {"symbols": ",".join(symbols), "timeframe": timeframe,
              "start": start.isoformat().replace("+00:00","Z"),
              "end": end.isoformat().replace("+00:00","Z"),
              "feed":"iex", "limit":limit, "sort":"asc", "adjustment":"split"}
    r = requests.get("https://data.alpaca.markets/v2/stocks/bars", params=params,
                     headers=alpaca_headers(), timeout=35)
    if r.status_code == 400 and len(symbols) > 1:
        mid = len(symbols)//2
        left = fetch_bars(symbols[:mid], timeframe, start, end, limit)
        right = fetch_bars(symbols[mid:], timeframe, start, end, limit)
        return {**left, **right}
    if r.status_code == 400:
        return {}
    if r.status_code == 429:
        raise RuntimeError("Alpaca rate limit reached. Wait before scanning the next batch.")
    r.raise_for_status()
    return r.json().get("bars", {})

def frame_for(payload, symbol):
    rows = payload.get(symbol, [])
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    d["time"] = pd.to_datetime(d["t"], utc=True)
    for c in ["o","h","l","c","v"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.sort_values("time")

def scan_batch(batch):
    now = datetime.now(timezone.utc)
    payload = fetch_bars(batch["alpaca_symbol"].tolist(), "5Min",
                         now-timedelta(days=5), now, 1000)
    rows = []
    for _, item in batch.iterrows():
        d = frame_for(payload, item["alpaca_symbol"])
        if len(d) < 2:
            continue
        today = d[d.time.dt.date == now.date()]
        base = float(today.iloc[0].o) if len(today) else float(d.iloc[0].o)
        price = float(d.iloc[-1].c)
        if base <= 0 or price <= 0:
            continue
        change = (price/base-1)*100
        prior = d[d.time.dt.date != now.date()]
        avg_vol = float(prior.v.mean()) if len(prior) else 0
        rvol = float(d.iloc[-1].v)/avg_vol if avg_vol else 0
        score = min(100, max(0, 35 + change*3 + min(rvol,10)*4))
        rows.append({"Ticker":item["alpaca_symbol"],"Trading 212 ticker":item["ticker"],
                     "Company":item.get("name",item.get("shortName","")),
                     "Price ($)":price,"Change (%)":change,
                     "Latest 5m volume":int(d.iloc[-1].v),
                     "Relative volume proxy":rvol,"Score":score})
    return rows

def chart_data(symbol, period):
    now = datetime.now(timezone.utc)
    settings = {"1D":("1Min",1),"5D":("5Min",5),"1M":("30Min",31),
                "3M":("1Day",93),"1Y":("1Day",366)}
    tf, days = settings[period]
    payload = fetch_bars([symbol], tf, now-timedelta(days=days), now, 1000)
    return frame_for(payload, symbol), tf

with st.sidebar:
    st.header("Scanner filters")
    batch_size = st.selectbox("Batch size", [20,30,40,50], index=2)
    min_price = st.number_input("Minimum price ($)", min_value=0.01, value=1.0)
    max_price = st.number_input("Maximum price ($)", min_value=0.1, value=20.0)
    min_change = st.number_input("Minimum daily change (%)", value=1.0)
    min_rvol = st.number_input("Minimum relative volume proxy", value=1.5)

for k,v in {"universe":None,"results":pd.DataFrame(),"cursor":0,
            "scanned":0,"selected":None,"errors":[]}.items():
    if k not in st.session_state:
        st.session_state[k] = v

t212_ok = bool(secret("TRADING212_API_KEY") and secret("TRADING212_API_SECRET"))
alpaca_ok = bool(secret("ALPACA_API_KEY") and
                 (secret("ALPACA_SECRET_KEY") or secret("ALPACA_API_SECRET")))
a,b,c = st.columns(3)
a.metric("Trading 212 API", "Ready" if t212_ok else "Needs credentials / CSV")
b.metric("Alpaca data", "Ready" if alpaca_ok else "Needs credentials")
c.metric("Market feed", "IEX · Basic")

csv_file = st.file_uploader("Optional Trading 212 instrument CSV", type="csv")
csv_df = None
if csv_file:
    csv_df = pd.read_csv(csv_file)
    required = {"ticker","type","currencyCode"}
    if not required.issubset(csv_df.columns):
        st.error("CSV must contain ticker, type, currencyCode columns.")
        csv_df = None
    else:
        csv_df = csv_df[(csv_df.type=="STOCK") & (csv_df.currencyCode=="USD")]

x,y = st.columns(2)
if x.button("Load / refresh verified universe", type="primary", use_container_width=True):
    try:
        t212_instruments.clear()
        alpaca_assets.clear()
        st.session_state.universe = verified_universe(csv_df)
        st.session_state.results = pd.DataFrame()
        st.session_state.cursor = 0
        st.session_state.scanned = 0
        st.session_state.errors = []
        st.success(f"{len(st.session_state.universe):,} instruments match Trading 212 and Alpaca active tradable US equities.")
    except Exception as e:
        st.error(f"Universe load failed: {e}")
if y.button("Clear scan results", use_container_width=True):
    st.session_state.results = pd.DataFrame()
    st.session_state.cursor = 0
    st.session_state.scanned = 0
    st.rerun()

u = st.session_state.universe
if u is not None:
    st.metric("Verified eligible stocks", f"{len(u):,}")
    if not u.empty and alpaca_ok:
        st.caption(f"Scanned {st.session_state.scanned:,} / {len(u):,} this session. Each tap checks one batch.")
        if st.button("🔎 Scan next batch", type="primary", use_container_width=True):
            try:
                start = st.session_state.cursor
                end = min(start+batch_size, len(u))
                rows = scan_batch(u.iloc[start:end])
                if rows:
                    old = st.session_state.results
                    new = pd.DataFrame(rows)
                    st.session_state.results = (pd.concat([old,new],ignore_index=True)
                                                if not old.empty else new).drop_duplicates("Ticker",keep="last")
                st.session_state.scanned += end-start
                st.session_state.cursor = 0 if end >= len(u) else end
                st.success(f"Batch checked: {end-start} instruments; usable IEX data returned for {len(rows)}.")
            except Exception as e:
                st.session_state.errors.append(str(e))
                st.error(str(e))
        if st.button("Reset full-market rotation"):
            st.session_state.cursor=0
            st.session_state.scanned=0
            st.session_state.results=pd.DataFrame()
            st.session_state.errors=[]
            st.rerun()

r = st.session_state.results
if not r.empty:
    f = r[(r["Price ($)"]>=min_price)&(r["Price ($)"]<=max_price)&
          (r["Change (%)"]>=min_change)&(r["Relative volume proxy"]>=min_rvol)].copy()
    f = f.sort_values("Score",ascending=False)
    m1,m2,m3=st.columns(3)
    m1.metric("Successfully analysed",len(r))
    m2.metric("Passing filters",len(f))
    m3.metric("Highest score",f"{r['Score'].max():.0f}/100")
    st.subheader("Clickable stock opportunities")
    st.caption("Tap a row to open the stock's individual chart below.")
    shown=f.copy()
    for col in ["Price ($)","Change (%)","Relative volume proxy","Score"]:
        shown[col]=shown[col].round(2)
    event=st.dataframe(shown,use_container_width=True,hide_index=True,
                       on_select="rerun",selection_mode="single-row",key="stocks")
    selected=event.selection.rows
    if selected:
        st.session_state.selected=str(f.iloc[selected[0]]["Ticker"])
        st.rerun()
    if f.empty:
        st.info("No stocks currently meet every filter. Lower the thresholds or scan more batches.")

st.divider()
st.subheader("Individual stock chart and details")
if not r.empty:
    choices=sorted(r.Ticker.unique().tolist())
    current=st.session_state.selected
    if current not in choices:
        current=choices[0]
    symbol=st.selectbox("Select a stock",choices,index=choices.index(current))
    st.session_state.selected=symbol
    item=r[r.Ticker==symbol].iloc[-1]
    st.markdown(f"### {item.get('Company','')} · `{symbol}`")
    q1,q2,q3,q4=st.columns(4)
    q1.metric("Last scanned price",f"${item['Price ($)']:.4f}")
    q2.metric("Change",f"{item['Change (%)']:+.2f}%")
    q3.metric("Latest 5m volume",f"{item['Latest 5m volume']:,}")
    q4.metric("Relative volume proxy",f"{item['Relative volume proxy']:.2f}x")
    period=st.radio("Chart period",["1D","5D","1M","3M","1Y"],index=1,horizontal=True)
    auto_live = st.toggle("Auto-refresh selected stock chart every 30 seconds", value=False)
    if auto_live:
        st_autorefresh(interval=30_000, key=f"chart_refresh_{symbol}")
    try:
        d,tf=chart_data(symbol,period)
        if d.empty:
            st.warning("No IEX chart bars returned for this symbol / period.")
        else:
            fig=go.Figure(go.Candlestick(x=d.time,open=d.o,high=d.h,low=d.l,close=d.c,name=symbol))
            fig.update_layout(template="plotly_dark",height=430,xaxis_rangeslider_visible=False,
                              yaxis_title="USD",xaxis_title="Time (UTC)")
            st.plotly_chart(fig,use_container_width=True)
            vf=go.Figure(go.Bar(x=d.time,y=d.v,name="Volume"))
            vf.update_layout(template="plotly_dark",height=200,yaxis_title="Shares traded")
            st.plotly_chart(vf,use_container_width=True)
            st.caption(f"Interval: {tf} · Last bar: {d.time.iloc[-1].strftime('%Y-%m-%d %H:%M UTC')} · Alpaca IEX.")
    except Exception as e:
        st.error(f"Chart request failed: {e}")
    st.markdown("**Verified Trading 212 ticker**")
    st.code(str(item["Trading 212 ticker"]))
    st.link_button("Open Trading 212", "https://www.trading212.com/",use_container_width=True)
    st.caption("Copy the exact ticker above and search it in Trading 212. Its public metadata API does not document a stable per-instrument web deep-link, so this app avoids inventing one.")
    if st.button("Refresh this chart now",use_container_width=True):
        st.rerun()
else:
    st.info("Scan some batches first. Then tap a stock in the results table to view its chart.")

if st.session_state.errors:
    with st.expander("Scan diagnostics"):
        for e in st.session_state.errors[-15:]:
            st.write("• "+e)

st.divider()
st.caption("Alpaca Basic uses IEX, not the consolidated US market feed. IEX coverage is partial and prices/volume can differ from Trading 212. Charts refresh when requested; they are not guaranteed exchange-wide real-time prices. The scanner never places orders.")
