import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

st.set_page_config(page_title="₹ RUPEES", page_icon="₹", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.4rem;}
h1 {letter-spacing: 1px;}
[data-testid="stMetric"] {background: #111827; padding: 14px; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)

st.title("₹ RUPEES")
st.caption("TRADING TERMINAL  |  FREE YAHOO FINANCE DATA  |  TRIAL VERSION")

@st.cache_data(ttl=300, show_spinner=False)
def load_history(symbol, period="1y", interval="1d"):
    data = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=False)
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna(how="all")

def fmt_num(value):
    try:
        return f"{float(value):,.2f}"
    except Exception:
        return "—"

def add_indicators(df):
    df = df.copy()
    close = df["Close"]
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["AvgVolume20"] = df["Volume"].rolling(20).mean()
    df["RelVolume"] = df["Volume"] / df["AvgVolume20"].replace(0, np.nan)
    return df

@st.cache_data(ttl=300, show_spinner=False)
def market_quote(symbol):
    hist = load_history(symbol, "5d", "1d")
    if hist.empty:
        return None
    close = hist["Close"].dropna()
    if close.empty:
        return None
    latest = float(close.iloc[-1])
    previous = float(close.iloc[-2]) if len(close) > 1 else latest
    change = latest - previous
    pct = (change / previous * 100) if previous else 0
    return latest, change, pct

with st.sidebar:
    st.header("₹ RUPEES")
    page = st.radio("Navigation", [
        "Market Snapshot", "Equity", "Charts & Analysis",
        "Watchlist", "Paper Trading", "About"
    ])
    st.caption("Yahoo Finance data may be delayed or incomplete.")
    if st.button("Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

if page == "Market Snapshot":
    st.subheader("Market Snapshot")
    indices = [
        ("NIFTY 50", "^NSEI"),
        ("BANK NIFTY", "^NSEBANK"),
        ("SENSEX", "^BSESN"),
        ("INDIA VIX", "^INDIAVIX"),
    ]
    cols = st.columns(4)
    for col, (name, symbol) in zip(cols, indices):
        with col:
            q = market_quote(symbol)
            if q:
                price, change, pct = q
                st.metric(name, fmt_num(price), f"{change:+.2f} ({pct:+.2f}%)")
            else:
                st.metric(name, "Unavailable", "Yahoo data unavailable")
    st.divider()
    st.markdown("#### Market Movers — Nifty 50 sample")
    symbols = ["RELIANCE.NS","HDFCBANK.NS","ICICIBANK.NS","INFY.NS","TCS.NS",
               "ITC.NS","SBIN.NS","BHARTIARTL.NS","LT.NS","TATAMOTORS.NS"]
    rows = []
    for symbol in symbols:
        q = market_quote(symbol)
        if q:
            rows.append({"Symbol": symbol.replace(".NS",""), "Price": q[0],
                         "Change": q[1], "Change %": q[2]})
    if rows:
        movers = pd.DataFrame(rows).sort_values("Change %", ascending=False)
        left, right = st.columns(2)
        with left:
            st.markdown("**Gainers**")
            st.dataframe(movers.head(5), use_container_width=True, hide_index=True)
        with right:
            st.markdown("**Losers**")
            st.dataframe(movers.tail(5).sort_values("Change %"), use_container_width=True, hide_index=True)
    else:
        st.warning("Market data could not be loaded. Try Refresh data.")

elif page == "Equity":
    st.subheader("Equity Market")
    st.caption("Enter Yahoo Finance NSE symbol with .NS suffix.")
    symbols_text = st.text_input("Symbols (comma separated)", "RELIANCE.NS,HDFCBANK.NS,INFY.NS,TCS.NS,SBIN.NS")
    if st.button("Load Equity Data"):
        rows = []
        for symbol in [s.strip().upper() for s in symbols_text.split(",") if s.strip()]:
            hist = load_history(symbol, "1y")
            if hist.empty:
                continue
            close = hist["Close"].dropna()
            vol = hist["Volume"].dropna()
            rows.append({
                "Symbol": symbol, "LTP": float(close.iloc[-1]),
                "Change %": float((close.iloc[-1]/close.iloc[-2]-1)*100) if len(close)>1 else 0,
                "52W High": float(close.max()), "52W Low": float(close.min()),
                "Volume": int(vol.iloc[-1]) if len(vol) else 0
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.warning("No data returned for the entered symbols.")

elif page == "Charts & Analysis":
    st.subheader("Charts & Technical Analysis")
    symbol = st.text_input("Yahoo symbol", "RELIANCE.NS").strip().upper()
    period = st.selectbox("History", ["1mo","3mo","6mo","1y","2y","5y"], index=3)
    if st.button("Analyze"):
        hist = load_history(symbol, period)
        if hist.empty:
            st.error("No data available for this symbol.")
        else:
            data = add_indicators(hist)
            last = data.iloc[-1]
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Close", fmt_num(last["Close"]))
            c2.metric("RSI (14)", fmt_num(last["RSI"]))
            c3.metric("EMA 20", fmt_num(last["EMA20"]))
            c4.metric("Relative Volume", fmt_num(last["RelVolume"]))
            st.line_chart(data[["Close","EMA20","EMA50"]].dropna(), use_container_width=True)
            st.line_chart(data[["MACD","Signal"]].dropna(), use_container_width=True)
            rsi = last["RSI"]
            trend = "Bullish" if last["Close"] > last["EMA20"] > last["EMA50"] else (
                "Bearish" if last["Close"] < last["EMA20"] < last["EMA50"] else "Mixed / Wait")
            st.markdown(f"**Rule-based trend:** {trend}")
            st.markdown(f"**RSI reading:** {fmt_num(rsi)}")
            if pd.notna(rsi) and rsi >= 70:
                st.warning("RSI is in the overbought zone; avoid treating this alone as a sell signal.")
            elif pd.notna(rsi) and rsi <= 30:
                st.warning("RSI is in the oversold zone; wait for price confirmation.")
            st.caption("Educational technical analysis only; not a buy/sell recommendation.")

elif page == "Watchlist":
    st.subheader("Watchlist")
    default = "RELIANCE.NS,HDFCBANK.NS,INFY.NS,TCS.NS,SBIN.NS"
    symbols_text = st.text_area("Your symbols", default, height=100)
    rows = []
    for symbol in [s.strip().upper() for s in symbols_text.split(",") if s.strip()]:
        q = market_quote(symbol)
        if q:
            rows.append({"Symbol": symbol, "Price": q[0], "Change": q[1], "Change %": q[2]})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Enter symbols separated by commas to view the watchlist.")

elif page == "Paper Trading":
    st.subheader("Paper Trading")
    st.info("Trial simulator only. Orders are not sent to any broker and no real money is used.")
    if "paper_cash" not in st.session_state:
        st.session_state.paper_cash = 100000.0
    if "paper_positions" not in st.session_state:
        st.session_state.paper_positions = []
    a,b = st.columns(2)
    with a:
        st.metric("Virtual Cash", f"₹ {st.session_state.paper_cash:,.2f}")
    with b:
        st.metric("Open Paper Positions", len(st.session_state.paper_positions))
    with st.form("paper_order"):
        symbol = st.text_input("Yahoo symbol", "RELIANCE.NS").strip().upper()
        side = st.selectbox("Side", ["BUY", "SELL"])
        qty = st.number_input("Quantity", min_value=1, value=1, step=1)
        submitted = st.form_submit_button("Place Virtual Order")
    if submitted:
        q = market_quote(symbol)
        if not q:
            st.error("Unable to fetch latest Yahoo price.")
        else:
            price = q[0]
            amount = price * qty
            if side == "BUY" and amount > st.session_state.paper_cash:
                st.error("Insufficient virtual cash.")
            else:
                st.session_state.paper_cash += (-amount if side == "BUY" else amount)
                st.session_state.paper_positions.append({
                    "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Symbol": symbol, "Side": side, "Qty": int(qty), "Price": price
                })
                st.success(f"Virtual {side} order recorded at ₹{price:,.2f}.")
    if st.session_state.paper_positions:
        st.dataframe(pd.DataFrame(st.session_state.paper_positions), use_container_width=True, hide_index=True)

else:
    st.subheader("About ₹ RUPEES")
    st.write("A standalone online trial trading dashboard using Yahoo Finance through the yfinance Python package.")
    st.markdown("""
    - No broker connection and no API key required.
    - Market data is unofficial, may be delayed, rate-limited, or unavailable.
    - Options-chain and open-interest data are not guaranteed by Yahoo Finance.
    - Paper trades are simulated and currently stored only in the active app session.
    - This app does not execute real trades.
    """)
    st.caption("Data source: Yahoo Finance via yfinance. Use for learning and research.")
