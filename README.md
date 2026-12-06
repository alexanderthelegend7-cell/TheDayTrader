# TradeTrace AI Pro — standalone research prototype

No broker or credentials required. Use privately, subject to data provider terms. Not a real-time trading service. Actionable signals are always disabled because feed quality is unverified. Research labels are heuristic, not probabilities or financial advice.

## Deploy
1. Extract ZIP. Create a private GitHub repo `tradetrace-ai-pro` and upload app.py, engine.py, requirements.txt and README.md at root.
2. At https://share.streamlit.io/ create an app using that repo, main branch and app.py. Set private access if available; otherwise run locally. No secrets required.
3. Click Scan market. Yahoo may rate-limit or block cloud IPs. Do not bypass restrictions.

Local: Python 3.11 or 3.12, `python -m pip install -r requirements.txt`, then `python -m streamlit run app.py`.

## Scope
20 editable NSE watchlist symbols, max 50; not official current Nifty 50 membership. Five/15/30 minute bars, EMA, RSI, MACD, session VWAP, ATR, prior range and relative volume. Score uses six fixed rules; strong threshold ±80, normal ±60. Last bar timestamp and freshness shown; weekends and standard hours checked, not an exchange holiday calendar. No current live trade recommendation. News headline context fetched on demand, not scored. Backtest uses next open, conservative stop-first, 2R target, round-trip cost assumption, last available bar exit; missing bars and incomplete sessions may distort results. No portfolio simulation, model calibration or out-of-sample validation. No ML/LLM, official exchange feed, macro/sector or institutional data yet. No unattended monitoring.

Sources: https://ranaroussi.github.io/yfinance/ and https://news.google.com/ ; https://docs.streamlit.io/deploy/streamlit-community-cloud . Check current data usage terms before deployment.
