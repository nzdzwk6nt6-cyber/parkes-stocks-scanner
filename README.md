# Parkes Stock Scanner — starter project

A Streamlit dashboard for a user-defined watchlist of up to 30 US equities using Alpaca's IEX market-data feed.

## What it does
- Retrieves latest stock snapshots for selected symbols.
- Calculates daily price change, estimated relative volume, observed 5-minute momentum and quoted spread.
- Ranks the watchlist using a transparent rule-based score.
- Refreshes the dashboard at a selectable interval.
- Does not place trades.

## Important data limitations
The free Alpaca Basic equity feed is IEX-only, not the full consolidated US market. Its free plan has limited real-time coverage and a 30-symbol websocket subscription limit. This app uses snapshot requests and should be treated as a watchlist scanner, not a comprehensive market-wide scanner. Verify current Alpaca plan terms before relying on it. The IEX feed's volume and quotes can differ materially from consolidated market data and Trading 212.

The 5-minute momentum figure is calculated from observations collected while the app is running; it is not a historical 5-minute indicator on first launch. Relative volume is an estimate based on the current daily volume and average daily volume, scaled by elapsed regular-session time. It is not a guarantee of unusual market-wide volume.

## Deploy from an iPad
1. Create a GitHub account and a new repository.
2. Upload `app.py` and `requirements.txt` to the repository.
3. Create a Streamlit Community Cloud account at https://share.streamlit.io and connect GitHub.
4. Choose **Create app**, select your repository, and set the main file path to `app.py`.
5. In Streamlit's app settings, open **Secrets** and add:

```toml
ALPACA_API_KEY = "your_key_here"
ALPACA_SECRET_KEY = "your_secret_here"
```

6. Save/redeploy. Open the app URL in Safari.

## Obtain market-data credentials
Create an Alpaca account at https://alpaca.markets/ and generate API credentials. Use market-data credentials only. Do not put keys in GitHub, screenshots, or chat. Store them only in Streamlit's Secrets settings.

## Editing the watchlist
Use the Watchlist text box in the app's sidebar. Enter ticker symbols separated by commas. The starter is limited to 30 symbols.

## Disclaimer