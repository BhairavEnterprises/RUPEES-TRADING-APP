# ₹ RUPEES Trading App

Standalone trial trading dashboard built with Streamlit and Yahoo Finance (`yfinance`).

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Upload `app.py`, `requirements.txt`, and `README.md` to a GitHub repository.
2. Open https://share.streamlit.io/
3. Connect GitHub, choose the repository and branch, and set Main file path to `app.py`.
4. Deploy.

## Important limitations

- Yahoo Finance access through `yfinance` is unofficial and may be delayed, rate-limited, or unavailable.
- No broker API, API key, or real-money order execution is included.
- Paper trades are simulated and held in Streamlit session state; they are not durable across sessions/restarts.
- Option-chain/OI information is not guaranteed.
