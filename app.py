"""
CARD Model — Real-Time NSE Stock Forecasting App
Race view: actual price vs CARD predictions side by side
Run: streamlit run app.py
"""

import sys
import json
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from datetime import datetime, timedelta, timezone
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from card_model import CARD, CARDConfig

MODELS_DIR = ROOT / "models"
LOGS_DIR   = ROOT / "logs"


def company_to_ticker(company: str) -> str:
    name = company.replace("_minute", "").strip()
    special = {
        "BAJAJ-AUTO": "BAJAJ-AUTO.NS",
        "MM":         "M&M.NS",
        "NIFTY 50":   "^NSEI",
        "NIFTY BANK": "^NSEBANK",
    }
    return special.get(name, f"{name}.NS")


st.set_page_config(
    page_title="CARD — Live NSE Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.metric-card {
    background: #1e1e2e;
    border-radius: 10px;
    padding: 14px 18px;
    border: 1px solid #313244;
    margin-bottom: 8px;
}
.metric-label {
    color: #a6adc8; font-size: 11px; margin-bottom: 4px;
    text-transform: uppercase; letter-spacing: 0.5px;
}
.metric-value { color: #cdd6f4; font-size: 22px; font-weight: 700; }
.metric-sub   { color: #6c7086; font-size: 11px; margin-top: 4px; }
.up   { color: #a6e3a1 !important; }
.down { color: #f38ba8 !important; }
</style>
""", unsafe_allow_html=True)


# ── Market helpers ─────────────────────────────────────────────────────────────
def is_market_open() -> bool:
    IST = timezone(timedelta(hours=5, minutes=30))
    now = datetime.now(IST)
    if now.weekday() >= 5:
        return False
    o = now.replace(hour=9,  minute=15, second=0, microsecond=0)
    c = now.replace(hour=15, minute=30, second=0, microsecond=0)
    return o <= now <= c


# ── Data fetching ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def fetch_data(ticker: str, days: int = 5):
    """
    Fetch last N days of 1-min data.
    Returns full DataFrame with DatetimeIndex (UTC stripped, IST assumed).
    """
    try:
        import yfinance as yf
        df = yf.Ticker(ticker).history(period=f"{days}d", interval="1m")
        if df.empty:
            return None
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["open", "high", "low", "close", "volume"]
        df.index = pd.to_datetime(df.index)
        # Strip timezone for clean display
        if df.index.tz is not None:
            df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
        # Keep only market hours
        tod = df.index.hour * 60 + df.index.minute
        df  = df[(tod >= 555) & (tod <= 930)].dropna()
        return df if len(df) >= 15 else None
    except Exception as e:
        st.error(f"Data fetch error: {e}")
        return None


def get_available_dates(df: pd.DataFrame) -> list:
    return sorted(df.index.normalize().unique().tolist(), reverse=True)


def get_day_df(df: pd.DataFrame, date) -> pd.DataFrame:
    return df[df.index.normalize() == pd.Timestamp(date)].copy()


# ── Model ──────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(company: str):
    path = MODELS_DIR / f"{company}_best.pth"
    if not path.exists():
        return None
    cfg   = CARDConfig()
    model = CARD(cfg)
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model


@st.cache_data
def get_trained_companies():
    if not MODELS_DIR.exists():
        return []
    return sorted(f.stem.replace("_best", "") for f in MODELS_DIR.glob("*_best.pth"))


def load_result(company):
    p = LOGS_DIR / f"{company}_result.json"
    return json.load(open(p)) if p.exists() else {}


# ── Inference ──────────────────────────────────────────────────────────────────
def run_inference(model, window: np.ndarray) -> np.ndarray:
    """window: (15, 5) raw OHLCV with log-volume. Returns (15,) predicted close."""
    mean   = window.mean(axis=0)
    std    = window.std(axis=0)
    std    = np.maximum(std, np.abs(mean) * 0.001 + 1e-8)
    x_norm = (window - mean) / std
    x_t    = torch.tensor(x_norm.T, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        pred_norm = model(x_t).squeeze(0).numpy()
    return pred_norm * std[3] + mean[3]


def build_race_series(day_df: pd.DataFrame, model) -> tuple:
    """
    For every minute from bar 15 onward, run the model on the
    preceding 15 bars and record the prediction for +1 minute ahead.

    Returns:
        actual_times  : list of time strings (full day)
        actual_close  : np.ndarray of actual close prices
        pred_times    : list of time strings (bar 16 onward, one per step)
        pred_close    : np.ndarray of predicted close at each step (the +1 min ahead value)
        pred_bands_lo : lower band (min of 15-step prediction)
        pred_bands_hi : upper band (max of 15-step prediction)
    """
    actual_times = [t.strftime("%H:%M") for t in day_df.index]
    actual_close = day_df["close"].values.copy()

    pred_times    = []
    pred_close    = []   # predicted close for the NEXT minute (t+1)
    pred_full     = []   # full 15-step prediction at each step

    vals = day_df[["open", "high", "low", "close", "volume"]].values.copy().astype(np.float32)
    vals[:, 4] = np.log1p(vals[:, 4])   # log-transform volume

    for i in range(15, len(vals)):
        window = vals[i - 15 : i]        # last 15 bars
        pred   = run_inference(model, window)   # (15,) ahead
        pred_times.append(day_df.index[i].strftime("%H:%M"))
        pred_close.append(float(pred[0]))       # +1 min ahead
        pred_full.append(pred)

    pred_close = np.array(pred_close)
    return actual_times, actual_close, pred_times, pred_close, pred_full


# ── Chart ──────────────────────────────────────────────────────────────────────
def build_race_chart(
    actual_times, actual_close,
    pred_times, pred_close,
    company, ticker, selected_date
):
    """
    Racing lines chart:
      - Blue  : actual close price every minute
      - Red   : model's predicted close for that minute (made 1 min earlier)
    """
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.78, 0.22],
        shared_xaxes=True,
        vertical_spacing=0.03,
    )

    # ── Actual price ──
    fig.add_trace(go.Scatter(
        x=actual_times, y=actual_close,
        name="Actual Close",
        line=dict(color="#89b4fa", width=2.5),
        mode="lines",
        hovertemplate="%{x}  ₹%{y:.2f}<extra>Actual</extra>",
    ), row=1, col=1)

    # ── CARD prediction (shifted: pred made at t-1, plotted at t) ──
    fig.add_trace(go.Scatter(
        x=pred_times, y=pred_close,
        name="CARD Predicted Close",
        line=dict(color="#f38ba8", width=2.5, dash="dot"),
        mode="lines",
        hovertemplate="%{x}  ₹%{y:.2f}<extra>CARD Predicted</extra>",
    ), row=1, col=1)

    # ── Error shading between actual and predicted ──
    # Build a filled region showing where model was wrong
    common_times = pred_times   # pred starts at bar 16
    # actual values at those times
    actual_at_pred = actual_close[15 : 15 + len(pred_times)]

    fig.add_trace(go.Scatter(
        x=common_times + common_times[::-1],
        y=list(actual_at_pred) + list(pred_close[::-1]),
        fill="toself",
        fillcolor="rgba(249,226,175,0.08)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Prediction error band",
        hoverinfo="skip",
        showlegend=True,
    ), row=1, col=1)

    # ── MAE per minute as bar chart (bottom panel) ──
    actual_at_pred = actual_close[15 : 15 + len(pred_times)]
    errors = np.abs(pred_close - actual_at_pred)
    err_colors = [
        "#a6e3a1" if e < np.median(errors) else "#f38ba8"
        for e in errors
    ]
    fig.add_trace(go.Bar(
        x=pred_times, y=errors,
        name="|Error| ₹",
        marker_color=err_colors,
        opacity=0.8,
        hovertemplate="%{x}  |err|=₹%{y:.2f}<extra></extra>",
    ), row=2, col=1)

    # Running average error line
    running_mae = pd.Series(errors).expanding().mean().values
    fig.add_trace(go.Scatter(
        x=pred_times, y=running_mae,
        name="Running MAE",
        line=dict(color="#f9e2af", width=1.5, dash="dot"),
        mode="lines",
        hovertemplate="Avg MAE so far: ₹%{y:.2f}<extra></extra>",
    ), row=2, col=1)

    date_str = pd.Timestamp(selected_date).strftime("%d %b %Y")
    fig.update_layout(
        title=dict(
            text=(
                f"<b>{company}</b>  "
                f"<span style='color:#6c7086;font-size:14px'>({ticker})  {date_str}</span>"
            ),
            font=dict(size=20, color="#cdd6f4"),
            x=0.01,
        ),
        plot_bgcolor="#1e1e2e",
        paper_bgcolor="#181825",
        font=dict(color="#cdd6f4"),
        height=600,
        margin=dict(l=60, r=40, t=70, b=40),
        hovermode="x unified",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="left", x=0,
            font=dict(size=11), bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(showgrid=True, gridcolor="#313244"),
        xaxis2=dict(
            title="Time (IST)", showgrid=True,
            gridcolor="#313244", tickfont=dict(color="#a6adc8"),
        ),
        yaxis=dict(
            title="Price (₹)", showgrid=True, gridcolor="#313244",
            tickfont=dict(color="#a6adc8"), title_font=dict(color="#cdd6f4"),
        ),
        yaxis2=dict(
            title="|Error| ₹", showgrid=False,
            tickfont=dict(color="#a6adc8"), title_font=dict(color="#cdd6f4"),
        ),
    )
    return fig, errors, actual_at_pred


# ── Main ───────────────────────────────────────────────────────────────────────
def main():

    # Header
    h1, h2 = st.columns([3, 1])
    with h1:
        st.markdown("# 📈 CARD — Live NSE Forecasting")
        st.markdown("*Actual price vs CARD model predictions — racing lines view*")
    with h2:
        st.markdown("<br>", unsafe_allow_html=True)
        if is_market_open():
            st.success("🟢 Market Open")
        else:
            st.warning("🔴 Market Closed — historical data")
        st.caption(f"Refreshed: {datetime.now().strftime('%H:%M:%S')}")
    st.divider()

    # Sidebar
    with st.sidebar:
        st.markdown("### 🏢 Company")
        companies = get_trained_companies()
        if not companies:
            st.error("No trained models found in models/")
            st.stop()

        company = st.selectbox(
            "Select stock", companies,
            format_func=lambda x: x.replace("_minute", ""),
        )
        ticker = company_to_ticker(company)
        st.caption(f"NSE ticker: `{ticker}`")

        st.divider()
        st.markdown("### ⚙️ Settings")
        auto_refresh = st.toggle("Auto-refresh every 60s", value=False)

        st.divider()
        result = load_result(company)
        if result:
            st.markdown("### 📊 Model Stats")
            st.metric("Test MAE",   f"₹{result.get('test_mae', 0):.4f}")
            st.metric("Test MSE",   f"{result.get('test_mse', 0):.4f}")
            st.metric("Best epoch", result.get("best_epoch", "?"))

        st.divider()
        if st.button("🔄 Refresh Now", use_container_width=True, type="primary"):
            st.cache_data.clear()
            st.rerun()

    # Fetch data
    with st.spinner(f"Fetching data for {ticker}..."):
        df = fetch_data(ticker, days=5)

    if df is None:
        st.error(f"Could not fetch data for `{ticker}`. Try refreshing.")
        st.stop()

    # Date picker
    available_dates = get_available_dates(df)
    date_labels     = [pd.Timestamp(d).strftime("%A, %d %b %Y") for d in available_dates]

    col_date, col_info = st.columns([2, 3])
    with col_date:
        selected_label = st.selectbox(
            "📅 Select trading day",
            date_labels,
            index=0,
            help="Pick any of the last 5 trading days"
        )
        selected_date = available_dates[date_labels.index(selected_label)]

    day_df = get_day_df(df, selected_date)

    if len(day_df) < 16:
        st.warning(f"Not enough data for {selected_label} (need at least 16 bars, got {len(day_df)}).")
        st.stop()

    with col_info:
        st.markdown("<br>", unsafe_allow_html=True)
        o   = float(day_df["open"].iloc[0])
        c   = float(day_df["close"].iloc[-1])
        h   = float(day_df["high"].max())
        l   = float(day_df["low"].min())
        chg = c - o
        pct = chg / o * 100
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("Open",  f"₹{o:,.2f}")
        col_b.metric("Close", f"₹{c:,.2f}", f"{'▲' if chg>=0 else '▼'} {abs(pct):.2f}%")
        col_c.metric("High",  f"₹{h:,.2f}")
        col_d.metric("Low",   f"₹{l:,.2f}")

    st.markdown("")

    # Load model and build race series
    model = load_model(company)
    if model is None:
        st.error(f"No trained model for **{company}**.")
        st.stop()

    with st.spinner("Running CARD model predictions across full day..."):
        actual_times, actual_close, pred_times, pred_close, pred_full = build_race_series(day_df, model)

    # Summary metrics
    actual_at_pred = actual_close[15 : 15 + len(pred_times)]
    errors         = np.abs(pred_close - actual_at_pred)
    mae            = float(errors.mean())
    rmse           = float(np.sqrt((errors**2).mean()))
    dir_actual     = np.sign(np.diff(actual_at_pred))
    dir_pred       = np.sign(np.diff(pred_close))
    dir_acc        = float((dir_actual == dir_pred).mean()) * 100

    m1, m2, m3, m4, m5 = st.columns(5)

    def clr(v): return "up" if v >= 0 else "down"

    with m1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Day Close</div>
            <div class="metric-value">₹{c:,.2f}</div>
            <div class="metric-sub {clr(chg)}">{'▲' if chg>=0 else '▼'} ₹{abs(chg):.2f} ({abs(pct):.2f}%)</div>
        </div>""", unsafe_allow_html=True)

    with m2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">MAE (this day)</div>
            <div class="metric-value">₹{mae:.4f}</div>
            <div class="metric-sub">Avg error per minute</div>
        </div>""", unsafe_allow_html=True)

    with m3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">RMSE (this day)</div>
            <div class="metric-value">₹{rmse:.4f}</div>
            <div class="metric-sub">Root mean sq error</div>
        </div>""", unsafe_allow_html=True)

    with m4:
        da_color = "up" if dir_acc >= 50 else "down"
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Direction Accuracy</div>
            <div class="metric-value {da_color}">{dir_acc:.1f}%</div>
            <div class="metric-sub">Up/down calls correct</div>
        </div>""", unsafe_allow_html=True)

    with m5:
        n_pred = len(pred_times)
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Predictions made</div>
            <div class="metric-value">{n_pred}</div>
            <div class="metric-sub">One per minute, all day</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Race chart
    fig, errors, actual_at_pred = build_race_chart(
        actual_times, actual_close,
        pred_times, pred_close,
        company.replace("_minute", ""), ticker, selected_date,
    )
    st.plotly_chart(fig, use_container_width=True)

    # How to read callout
    with st.expander("ℹ️ How to read this chart", expanded=False):
        st.markdown("""
**Blue line** — actual close price every minute throughout the trading day.

**Red dashed line** — what CARD predicted for each minute, based on the 15 minutes before it.
- At 9:31, the model saw 9:15–9:30 and predicted what 9:31 would be.
- At 9:32, the model saw 9:16–9:31 and predicted what 9:32 would be.
- And so on for every minute of the day.

**Yellow shading** — the gap between actual and predicted. Thinner = better.

**Bottom panel** — absolute error (₹) per minute. Green bars = below median error, red = above.
The dotted yellow line is the running average MAE as the day progresses.

The two lines racing each other show how closely CARD tracks real price movement.
        """)

    # Detailed table
    with st.expander("📋 Full prediction vs actual table", expanded=False):
        rows = []
        for i, (t, pred, actual) in enumerate(zip(pred_times, pred_close, actual_at_pred)):
            err = float(pred) - float(actual)
            rows.append({
                "Time"        : t,
                "Actual ₹"    : round(float(actual), 2),
                "Predicted ₹" : round(float(pred), 2),
                "Error ₹"     : round(err, 2),
                "|Error| ₹"   : round(abs(err), 2),
            })
        tbl = pd.DataFrame(rows)

        def color_err(v):
            return f"color: {'#a6e3a1' if v >= 0 else '#f38ba8'}"

        def color_abs(v):
            med = tbl["|Error| ₹"].median()
            return f"color: {'#a6e3a1' if v <= med else '#f38ba8'}"

        st.dataframe(
            tbl.style
               .map(color_err, subset=["Error ₹"])
               .map(color_abs, subset=["|Error| ₹"]),
            use_container_width=True,
            hide_index=True,
        )

    # Footer
    st.divider()
    st.caption(
        f"Data: Yahoo Finance · Model: CARD (ICLR 2024) · "
        f"Trained on Nifty 100 1-min data · "
        f"Updated: {datetime.now().strftime('%H:%M:%S')} IST"
    )

    if auto_refresh and is_market_open():
        time.sleep(60)
        st.cache_data.clear()
        st.rerun()


if __name__ == "__main__":
    main()