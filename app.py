import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from io import BytesIO
from datetime import date

st.set_page_config(page_title="₹ RUPEES", page_icon="₹", layout="wide")
st.title("₹ RUPEES")
st.caption("TRADING TERMINAL | FREE YAHOO FINANCE DATA | ATR RENKO TECHNICAL CHARTS")

INDEXES = {
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
}

TF = {
    "15min": ("60d", "15m", None),
    "30min": ("60d", "30m", None),
    "3hrs": ("730d", "60m", "3h"),
    "1day": ("5y", "1d", None),
    "1week": ("10y", "1wk", None),
    "M": ("max", "1mo", None),
    "Y": ("max", "1mo", "1y"),
}

@st.cache_data(ttl=300, show_spinner=False)
def get_data(symbol, period, interval):
    try:
        d = yf.download(symbol, period=period, interval=interval, auto_adjust=False,
                        progress=False, threads=False)
        if d is None or d.empty:
            return pd.DataFrame()
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        cols = ["Open", "High", "Low", "Close", "Volume"]
        if not set(cols).issubset(d.columns):
            return pd.DataFrame()
        return d[cols].dropna(subset=["Open", "High", "Low", "Close"])
    except Exception:
        return pd.DataFrame()

def resample_data(d, rule):
    if d.empty or not rule:
        return d
    return d.resample(rule).agg({
        "Open":"first", "High":"max", "Low":"min", "Close":"last", "Volume":"sum"
    }).dropna(subset=["Open","High","Low","Close"])

def indicators(d):
    x = d.copy()
    c, h, l = x.Close, x.High, x.Low
    prev = c.shift()
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    x["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    x["EMA20"] = c.ewm(span=20, adjust=False).mean()
    x["EMA50"] = c.ewm(span=50, adjust=False).mean()
    x["SMA200"] = c.rolling(200).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["RSI"] = 100 - 100/(1+rs)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    x["MACD"] = e12-e26
    x["MACD_Signal"] = x.MACD.ewm(span=9, adjust=False).mean()
    x["MACD_Hist"] = x.MACD-x.MACD_Signal
    # Supertrend (10, 3)
    atr10 = tr.ewm(alpha=1/10, adjust=False).mean()
    mid = (h+l)/2
    upper, lower = mid+3*atr10, mid-3*atr10
    fu, fl = upper.copy(), lower.copy()
    for i in range(1, len(x)):
        fu.iloc[i] = upper.iloc[i] if upper.iloc[i] < fu.iloc[i-1] or c.iloc[i-1] > fu.iloc[i-1] else fu.iloc[i-1]
        fl.iloc[i] = lower.iloc[i] if lower.iloc[i] > fl.iloc[i-1] or c.iloc[i-1] < fl.iloc[i-1] else fl.iloc[i-1]
    st_line = pd.Series(index=x.index, dtype=float)
    direction = pd.Series(index=x.index, dtype=int)
    if len(x):
        direction.iloc[0], st_line.iloc[0] = 1, fl.iloc[0]
    for i in range(1, len(x)):
        if direction.iloc[i-1] == 1:
            direction.iloc[i] = -1 if c.iloc[i] < fl.iloc[i] else 1
        else:
            direction.iloc[i] = 1 if c.iloc[i] > fu.iloc[i] else -1
        st_line.iloc[i] = fl.iloc[i] if direction.iloc[i] == 1 else fu.iloc[i]
    x["Supertrend"], x["ST_Direction"] = st_line, direction
    return x

def pivots(d):
    if len(d) < 2: return {}
    p = d.iloc[-2]
    h, l, c = float(p.High), float(p.Low), float(p.Close)
    pp = (h+l+c)/3
    return {"P":pp, "R1":2*pp-l, "S1":2*pp-h,
            "R2":pp+(h-l), "S2":pp-(h-l),
            "R3":h+2*(pp-l), "S3":l-2*(h-pp)}

def fibonacci(d):
    s = d.tail(min(120, len(d)))
    hi, lo = float(s.High.max()), float(s.Low.min())
    top, bottom = max(hi,lo), min(hi,lo)
    diff = top-bottom
    if diff <= 0: return {}
    return {"0%":top, "23.6%":top-.236*diff, "38.2%":top-.382*diff,
            "50%":top-.5*diff, "61.8%":top-.618*diff,
            "78.6%":top-.786*diff, "100%":bottom}

def atr_renko(d):
    # ATR(14) based standard Renko snapshot; brick size recalculates on refresh/timeframe change.
    brick = float(d.ATR.iloc[-1])
    if not np.isfinite(brick) or brick <= 0: return pd.DataFrame(), np.nan
    level, bricks = float(d.Close.iloc[0]), []
    for ts, val in d.Close.iloc[1:].items():
        price = float(val)
        while price >= level + brick:
            nxt = level + brick
            bricks.append((ts, level, nxt, "Up"))
            level = nxt
        while price <= level - brick:
            nxt = level - brick
            bricks.append((ts, level, nxt, "Down"))
            level = nxt
    return pd.DataFrame(bricks, columns=["Date","Open","Close","Direction"]), brick


def open_index_chart(symbol):
    """Navigate from a Market Snapshot index button to its chart."""
    st.session_state["chart_symbol"] = symbol
    st.session_state["nav_page"] = "Charts & Analysis"
    st.session_state["auto_load_chart"] = True


@st.cache_data(ttl=300, show_spinner=False)
def get_yahoo_option_chain(index_symbol):
    """
    Try Yahoo Finance's own options endpoint.
    Yahoo frequently does not publish NSE/BSE index option chains;
    return an explicit error instead of fabricating strikes.
    """
    try:
        ticker = yf.Ticker(index_symbol)
        expiries = list(ticker.options or [])
        if not expiries:
            return "", pd.DataFrame(), pd.DataFrame(), (
                "Yahoo Finance did not return option expiry dates for this index."
            )

        today = date.today()
        future_expiries = []
        for expiry_text in expiries:
            try:
                expiry_date = pd.to_datetime(expiry_text).date()
                if expiry_date >= today:
                    future_expiries.append((expiry_date, expiry_text))
            except Exception:
                continue

        if not future_expiries:
            return "", pd.DataFrame(), pd.DataFrame(), (
                "Yahoo Finance returned expiries, but none are on or after today's date."
            )

        expiry_date, expiry_text = sorted(future_expiries)[0]
        chain = ticker.option_chain(expiry_text)
        calls = chain.calls.copy() if chain.calls is not None else pd.DataFrame()
        puts = chain.puts.copy() if chain.puts is not None else pd.DataFrame()
        if calls.empty and puts.empty:
            return expiry_text, calls, puts, (
                "Yahoo Finance returned the expiry date but no CE/PE contracts."
            )
        return expiry_text, calls, puts, ""
    except Exception as exc:
        return "", pd.DataFrame(), pd.DataFrame(), (
            f"Yahoo Finance option-chain request failed: {type(exc).__name__}: {exc}"
        )


def select_nearest_strikes(chain, spot, count=20):
    """Select up to 20 available strikes nearest to the underlying spot."""
    if chain is None or chain.empty or "strike" not in chain.columns:
        return pd.DataFrame()
    out = chain.copy()
    out["strike"] = pd.to_numeric(out["strike"], errors="coerce")
    out = out.dropna(subset=["strike"])
    if out.empty:
        return out
    out["_distance_from_atm"] = (out["strike"] - float(spot)).abs()
    out = out.sort_values(["_distance_from_atm", "strike"]).head(count)
    out = out.sort_values("strike").drop(columns=["_distance_from_atm"])
    return out.reset_index(drop=True)


def make_option_excel(index_name, index_symbol, expiry, spot, calls, puts):
    """Create a workbook with separate CE and PE sheets plus a summary."""
    output = BytesIO()
    def excel_safe(frame):
        frame = frame.copy()
        for column in frame.columns:
            if pd.api.types.is_datetime64tz_dtype(frame[column]):
                frame[column] = frame[column].dt.tz_localize(None)
            elif frame[column].dtype == "object":
                frame[column] = frame[column].map(
                    lambda value: value.isoformat() if isinstance(value, pd.Timestamp) and value.tzinfo else value
                )
        return frame

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary = pd.DataFrame([{
            "Index": index_name,
            "Yahoo Symbol": index_symbol,
            "Underlying Spot": spot,
            "Next Available Expiry": expiry,
            "Data Source": "Yahoo Finance via yfinance",
            "Generated Date": date.today().isoformat(),
            "Note": "Only contracts returned by Yahoo Finance are included."
        }])
        summary.to_excel(writer, sheet_name="Summary", index=False)
        excel_safe(calls).to_excel(writer, sheet_name="CE_20_Strikes", index=False)
        excel_safe(puts).to_excel(writer, sheet_name="PE_20_Strikes", index=False)
    output.seek(0)
    return output.getvalue()


with st.sidebar:
    st.header("₹ RUPEES")
    st.session_state.setdefault("nav_page", "Market Snapshot")
    page = st.radio(
        "Navigation",
        ["Market Snapshot", "Equity", "Charts & Analysis", "Option Strike Analysis",
         "Watchlist", "Paper Trading", "About"],
        key="nav_page"
    )
    st.caption("Yahoo data can be delayed, rate-limited or incomplete.")
    if st.button("Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

if page == "Charts & Analysis":
    st.subheader("Advanced Technical Charts")
    a,b = st.columns([2,1])
    st.session_state.setdefault("chart_symbol", "^NSEI")
    symbol = a.text_input("Yahoo symbol", key="chart_symbol").strip().upper()
    timeframe = b.selectbox("Timeframe", list(TF.keys()), index=3)
    chart_type = st.radio("Chart type", ["Candlestick", "ATR Renko"], horizontal=True)
    c1,c2,c3,c4,c5 = st.columns(5)
    show_pivot = c1.checkbox("Pivot", True)
    show_fib = c2.checkbox("Fibonacci", True)
    show_st = c3.checkbox("Supertrend", True)
    show_ma = c4.checkbox("Moving Averages", True)
    show_vol = c5.checkbox("Volume", True)

    manual_load = st.button("Load Advanced Chart", type="primary")
    auto_load = st.session_state.pop("auto_load_chart", False)
    if manual_load or auto_load:
        period, interval, rule = TF[timeframe]
        raw = get_data(symbol, period, interval)
        raw = resample_data(raw, rule)
        data = indicators(raw) if not raw.empty else pd.DataFrame()
        st.session_state["adv_data"] = data
        st.session_state["adv_symbol"] = symbol
        st.session_state["adv_tf"] = timeframe
        st.session_state["adv_type"] = chart_type
        st.session_state["adv_flags"] = (show_pivot,show_fib,show_st,show_ma,show_vol)

    d = st.session_state.get("adv_data", pd.DataFrame())
    if isinstance(d, pd.DataFrame) and not d.empty:
        symbol = st.session_state.get("adv_symbol", symbol)
        timeframe = st.session_state.get("adv_tf", timeframe)
        chart_type = st.session_state.get("adv_type", chart_type)
        show_pivot,show_fib,show_st,show_ma,show_vol = st.session_state.get("adv_flags",(True,True,True,True,True))
        last = d.iloc[-1]
        m = st.columns(5)
        m[0].metric("Close", f"₹{last.Close:,.2f}")
        m[1].metric("ATR (14)", f"{last.ATR:.2f}")
        m[2].metric("RSI (14)", f"{last.RSI:.2f}" if pd.notna(last.RSI) else "—")
        m[3].metric("MACD", f"{last.MACD:.2f}")
        m[4].metric("Supertrend", "Bullish" if last.ST_Direction == 1 else "Bearish")
        st.caption(f"{symbol} | {timeframe} | Last candle: {d.index[-1]} | Yahoo Finance")

        pv, fib = pivots(d), fibonacci(d)
        if chart_type == "Candlestick":
            rows = 4 if show_vol else 3
            fig = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                vertical_spacing=.035, row_heights=[.58,.16,.16,.10] if show_vol else [.65,.18,.17],
                subplot_titles=["Price / Levels","RSI (14)","MACD","Volume"] if show_vol else ["Price / Levels","RSI (14)","MACD"])
            fig.add_trace(go.Candlestick(x=d.index,open=d.Open,high=d.High,low=d.Low,close=d.Close,name="Price"),row=1,col=1)
            if show_ma:
                for col,name in [("EMA20","EMA 20"),("EMA50","EMA 50"),("SMA200","SMA 200")]:
                    fig.add_trace(go.Scatter(x=d.index,y=d[col],name=name),row=1,col=1)
            if show_st:
                fig.add_trace(go.Scatter(x=d.index,y=d.Supertrend,name="Supertrend"),row=1,col=1)
            if show_pivot:
                for name,val in pv.items(): fig.add_hline(y=val,line_dash="dot",annotation_text=name,row=1,col=1)
            if show_fib:
                for name,val in fib.items(): fig.add_hline(y=val,line_dash="dash",annotation_text="Fib "+name,row=1,col=1)
            fig.add_trace(go.Scatter(x=d.index,y=d.RSI,name="RSI"),row=2,col=1)
            fig.add_hline(y=70,line_dash="dash",row=2,col=1); fig.add_hline(y=30,line_dash="dash",row=2,col=1)
            fig.add_trace(go.Scatter(x=d.index,y=d.MACD,name="MACD"),row=3,col=1)
            fig.add_trace(go.Scatter(x=d.index,y=d.MACD_Signal,name="Signal"),row=3,col=1)
            if show_vol: fig.add_trace(go.Bar(x=d.index,y=d.Volume,name="Volume"),row=4,col=1)
            fig.update_layout(height=900 if show_vol else 780,template="plotly_dark",xaxis_rangeslider_visible=False,legend_orientation="h")
            st.plotly_chart(fig,use_container_width=True)
        else:
            bricks, brick_size = atr_renko(d)
            if bricks.empty:
                st.warning("Not enough price movement/history to create Renko bricks.")
            else:
                fig = go.Figure()
                for _,r in bricks.iterrows():
                    color = "#00C087" if r.Direction=="Up" else "#F04452"
                    fig.add_trace(go.Bar(x=[r.Date],y=[brick_size],base=[min(r.Open,r.Close)],
                        width=None,marker_color=color,showlegend=False,hovertemplate=f"{r.Direction}<br>Open: {r.Open:.2f}<br>Close: {r.Close:.2f}<extra></extra>"))
                if show_pivot:
                    for name,val in pv.items(): fig.add_hline(y=val,line_dash="dot",annotation_text=name)
                if show_fib:
                    for name,val in fib.items(): fig.add_hline(y=val,line_dash="dash",annotation_text="Fib "+name)
                fig.update_layout(height=650,template="plotly_dark",title=f"ATR Renko | ATR(14) brick = ₹{brick_size:.2f}",showlegend=False)
                st.plotly_chart(fig,use_container_width=True)
                st.info(f"ATR Renko brick size uses latest ATR(14): ₹{brick_size:.2f}. It recalculates when you reload data or change timeframe.")

        st.subheader("Technical Indicator Readings")
        trend = "Bullish" if last.Close > last.EMA20 > last.EMA50 else ("Bearish" if last.Close < last.EMA20 < last.EMA50 else "Mixed / Wait")
        rows = [
            ("RSI (14)", round(float(last.RSI),2) if pd.notna(last.RSI) else "—", "Overbought" if pd.notna(last.RSI) and last.RSI>=70 else ("Oversold" if pd.notna(last.RSI) and last.RSI<=30 else "Neutral")),
            ("Supertrend (10,3)", round(float(last.Supertrend),2), "Bullish" if last.ST_Direction==1 else "Bearish"),
            ("ATR (14)", round(float(last.ATR),2), "Volatility"),
            ("EMA 20 / EMA 50", f"{last.EMA20:.2f} / {last.EMA50:.2f}", trend),
            ("MACD / Signal", f"{last.MACD:.2f} / {last.MACD_Signal:.2f}", "Bullish momentum" if last.MACD>last.MACD_Signal else "Bearish momentum")
        ]
        st.dataframe(pd.DataFrame(rows,columns=["Indicator","Value","Reading"]),use_container_width=True,hide_index=True)
        with st.expander("Pivot & Fibonacci values"):
            st.write("Classic pivots use previous completed candle H/L/C.")
            st.dataframe(pd.DataFrame(list(pv.items()),columns=["Pivot","Price"]),use_container_width=True,hide_index=True)
            st.write("Fibonacci levels use recent 120-bar high/low range.")
            st.dataframe(pd.DataFrame(list(fib.items()),columns=["Fib Level","Price"]),use_container_width=True,hide_index=True)
    else:
        st.info("Enter a Yahoo symbol, choose timeframe and chart type, then click Load Advanced Chart.")

elif page == "Market Snapshot":
    st.subheader("Market Snapshot")
    market_items = [
        ("NIFTY 50", "^NSEI"),
        ("BANK NIFTY", "^NSEBANK"),
        ("SENSEX", "^BSESN"),
        ("INDIA VIX", "^INDIAVIX"),
    ]
    cards = st.columns(4)
    for col, (name, sym) in zip(cards, market_items):
        q = get_data(sym, "5d", "1d")
        if not q.empty:
            c = q.Close.dropna()
            now = float(c.iloc[-1])
            prev = float(c.iloc[-2]) if len(c) > 1 else now
            col.metric(name, f"{now:,.2f}", f"{now-prev:+.2f} ({(now/prev-1)*100:+.2f}%)")
        else:
            col.metric(name, "Unavailable")
        if name in INDEXES:
            col.button(
                f"Open {name} Chart",
                key=f"open_chart_{name}",
                use_container_width=True,
                on_click=open_index_chart,
                args=(sym,)
            )
    st.caption("Yahoo Finance data may be delayed or incomplete.")
    st.info(
        "For NIFTY 50, BANK NIFTY and SENSEX, use the Open Chart button to load "
        "the index chart. Option strikes are under Option Strike Analysis."
    )

elif page == "Equity":
    st.subheader("Equity Market")
    syms=st.text_input("Yahoo Finance NSE symbols (.NS)", "RELIANCE.NS,HDFCBANK.NS,ICICIBANK.NS,INFY.NS,TCS.NS,SBIN.NS")
    if st.button("Load Equity Data"):
        out=[]
        for sym in [s.strip().upper() for s in syms.split(",") if s.strip()]:
            q=get_data(sym,"1y","1d")
            if not q.empty:
                c=q.Close.dropna()
                out.append({"Symbol":sym,"LTP":float(c.iloc[-1]),"52W High":float(q.High.max()),"52W Low":float(q.Low.min()),"Volume":int(q.Volume.iloc[-1])})
        if out: st.dataframe(pd.DataFrame(out),use_container_width=True,hide_index=True)
        else: st.warning("No Yahoo data returned.")

elif page == "Watchlist":
    st.subheader("Watchlist")
    st.text_area("Symbols (comma separated)","RELIANCE.NS,HDFCBANK.NS,INFY.NS,TCS.NS,SBIN.NS")

elif page == "Paper Trading":
    st.subheader("Paper Trading")
    st.info("Trial simulator placeholder. No broker connection or real orders.")

else:
    st.subheader("About ₹ RUPEES")
    st.markdown("- Free Yahoo Finance via yfinance; no API key or broker connection.\n- Candlestick + ATR(14) Renko charts.\n- Pivot, RSI, Supertrend (10,3), Fibonacci, ATR, EMA/SMA, MACD and Volume.\n- Intraday Yahoo history is limited by interval and may be delayed or unavailable.\n- Yahoo option chains for NSE/BSE indices may be unavailable; the app displays only returned contracts.\n- No real-money orders are executed.")
