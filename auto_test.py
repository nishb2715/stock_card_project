"""
AUTOMATED TESTING SCRIPT
=========================
Runs every 15 minutes during market hours (9:15 AM – 3:30 PM IST).
For each of the 25 selected companies:
  1. Fetches live 1-min OHLCV data from yfinance
  2. Runs CARD model → gets 15-min ahead predictions
  3. Saves predictions to CSV
  4. After 15 mins have passed, records actual prices and computes error
  5. Saves a chart screenshot as PNG

Run once before market opens (or anytime):
    python auto_test.py

It will sleep until 9:15 AM IST, then run every 15 minutes until 3:30 PM.
Run it every day for 10 days — all results accumulate in results/auto_test/

To run in background (so you can close terminal):
    Windows: pythonw auto_test.py
    OR just leave the terminal open
"""

import sys
import json
import time
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta, timezone
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from card_model import CARD, CARDConfig

MODELS_DIR  = ROOT / "models"
OUTPUT_DIR  = ROOT / "results" / "auto_test"
SHOTS_DIR   = OUTPUT_DIR / "screenshots"
CSV_PATH    = OUTPUT_DIR / "predictions_log.csv"
ERRORS_PATH = OUTPUT_DIR / "errors_log.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SHOTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler(OUTPUT_DIR / "run.log"),
        logging.StreamHandler(sys.stdout),
    ]
)
log = logging.getLogger(__name__)

# ── 25 companies to test (change these to whichever your prof wants) ───────────
TEST_COMPANIES = [
    "ABB", "ADANIENSOL", "ADANIENT", "ADANIGREEN", "ADANIPORTS",
    "ADANIPOWER", "AMBUJACEM", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJAJFINSV", "BAJFINANCE_minute", "BHARTIARTL_minute", "HDFCBANK_minute",
    "ICICIBANK_minute", "INFY_minute", "ITC_minute", "KOTAKBANK_minute", "RELIANCE_minute",
    "SBIN_minute", "TCS_minute", "TATASTEEL_minute", "TITAN_minute", "WIPRO_minute",
]

IST = timezone(timedelta(hours=5, minutes=30))
INTERVAL_MINUTES = 15


# ── Ticker mapping ─────────────────────────────────────────────────────────────
def company_to_ticker(company: str) -> str:
    name = company.replace("_minute", "").strip()
    special = {"BAJAJ-AUTO": "BAJAJ-AUTO.NS", "MM": "M&M.NS"}
    return special.get(name, f"{name}.NS")


# ── Model loading (cached in dict) ─────────────────────────────────────────────
_model_cache = {}

def get_model(company: str):
    if company in _model_cache:
        return _model_cache[company]
    path = MODELS_DIR / f"{company}_best.pth"
    if not path.exists():
        log.warning(f"No model for {company}, skipping")
        return None
    cfg   = CARDConfig()
    model = CARD(cfg)
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"])
    model.eval()
    _model_cache[company] = model
    log.info(f"Loaded model: {company}")
    return model


# ── Data fetching ──────────────────────────────────────────────────────────────
def fetch_today(ticker: str) -> pd.DataFrame | None:
    try:
        import yfinance as yf
        df = yf.Ticker(ticker).history(period="1d", interval="1m")
        if df.empty:
            return None
        df = df[["Open","High","Low","Close","Volume"]].copy()
        df.columns = ["open","high","low","close","volume"]
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
        tod = df.index.hour * 60 + df.index.minute
        df  = df[(tod >= 555) & (tod <= 930)].dropna()
        return df if len(df) >= 15 else None
    except Exception as e:
        log.error(f"Fetch error {ticker}: {e}")
        return None


# ── Inference ──────────────────────────────────────────────────────────────────
def run_inference(model, window: np.ndarray) -> np.ndarray:
    mean   = window.mean(axis=0)
    std    = window.std(axis=0)
    std    = np.maximum(std, np.abs(mean) * 0.001 + 1e-8)
    x_norm = (window - mean) / std
    x_t    = torch.tensor(x_norm.T, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        pred_norm = model(x_t).squeeze(0).numpy()
    return pred_norm * std[3] + mean[3]


# ── Screenshot ─────────────────────────────────────────────────────────────────
def save_screenshot(company, ticker, date_str, snapshot_time,
                    hist_times, hist_close, pred_times, pred_close):
    """Save chart as PNG using plotly kaleido."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(rows=1, cols=1)

        fig.add_trace(go.Scatter(
            x=hist_times, y=hist_close,
            name="Actual Close",
            line=dict(color="#89b4fa", width=2),
            mode="lines",
        ))
        fig.add_trace(go.Scatter(
            x=pred_times, y=pred_close,
            name="CARD Prediction",
            line=dict(color="#f38ba8", width=2.5, dash="dot"),
            mode="lines+markers",
            marker=dict(size=5, symbol="diamond"),
        ))
        fig.add_shape(
            type="line",
            x0=pred_times[0], x1=pred_times[0],
            y0=0, y1=1, xref="x", yref="paper",
            line=dict(color="#f9e2af", width=1.5, dash="dash"),
        )
        fig.update_layout(
            title=f"{company} ({ticker})  |  {date_str}  {snapshot_time}  |  CARD 15-min Forecast",
            plot_bgcolor="#1e1e2e", paper_bgcolor="#181825",
            font=dict(color="#cdd6f4"),
            height=450, width=1000,
            margin=dict(l=60, r=40, t=60, b=60),
            legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(title="Time (IST)", showgrid=True, gridcolor="#313244"),
            yaxis=dict(title="Price (₹)", showgrid=True, gridcolor="#313244"),
        )

        fname = SHOTS_DIR / f"{company}_{date_str}_{snapshot_time.replace(':','')}.png"
        fig.write_image(str(fname), format="png", scale=1.5)
        log.info(f"  Screenshot saved: {fname.name}")
        return str(fname)
    except Exception as e:
        log.warning(f"  Screenshot failed ({company}): {e}. Install kaleido: pip install kaleido")
        return None


# ── One snapshot for one company ───────────────────────────────────────────────
def snapshot_company(company: str, snapshot_dt: datetime) -> dict | None:
    ticker = company_to_ticker(company)
    model  = get_model(company)
    if model is None:
        return None

    df = fetch_today(ticker)
    if df is None:
        log.warning(f"  No data: {company}")
        return None

    # Input window = last 15 bars
    window = df.tail(15)[["open","high","low","close","volume"]].values.copy().astype(np.float32)
    window[:, 4] = np.log1p(window[:, 4])
    pred_prices  = run_inference(model, window)

    last_ts    = df.index[-1]
    pred_times = [(last_ts + timedelta(minutes=i+1)).strftime("%H:%M") for i in range(15)]
    hist_times = [t.strftime("%H:%M") for t in df.tail(60).index]
    hist_close = df.tail(60)["close"].values
    current    = float(df["close"].iloc[-1])

    date_str      = snapshot_dt.strftime("%Y-%m-%d")
    snapshot_time = snapshot_dt.strftime("%H:%M")

    # Save screenshot
    shot_path = save_screenshot(
        company, ticker, date_str, snapshot_time,
        hist_times, hist_close, pred_times, pred_prices,
    )

    # Build prediction rows
    rows = []
    for i, (t, p) in enumerate(zip(pred_times, pred_prices)):
        rows.append({
            "date"           : date_str,
            "snapshot_time"  : snapshot_time,
            "company"        : company,
            "ticker"         : ticker,
            "current_price"  : round(current, 4),
            "pred_minute"    : i + 1,
            "pred_time"      : t,
            "pred_price"     : round(float(p), 4),
            "screenshot"     : shot_path or "",
        })

    log.info(f"  ✓ {company:<30} current=₹{current:.2f}  pred+1=₹{pred_prices[0]:.2f}")
    return rows


# ── Error calculation (runs 15 mins after snapshot) ────────────────────────────
def calculate_errors(snapshot_dt: datetime):
    """
    Called ~15 minutes after a snapshot.
    Fetches updated prices and compares against stored predictions.
    """
    if not CSV_PATH.exists():
        return

    preds = pd.read_csv(CSV_PATH)
    date_str      = snapshot_dt.strftime("%Y-%m-%d")
    snapshot_time = snapshot_dt.strftime("%H:%M")

    # Get predictions from 15 minutes ago
    prev_time = (snapshot_dt - timedelta(minutes=15)).strftime("%H:%M")
    prev_rows = preds[
        (preds["date"] == date_str) &
        (preds["snapshot_time"] == prev_time) &
        (preds["pred_minute"] == 1)   # +1 min ahead prediction
    ]

    if prev_rows.empty:
        return

    error_rows = []
    for _, row in prev_rows.iterrows():
        company = row["company"]
        ticker  = company_to_ticker(company)
        df      = fetch_today(ticker)
        if df is None:
            continue

        # Find actual price at pred_time
        pred_t = row["pred_time"]
        mask   = df.index.strftime("%H:%M") == pred_t
        if not mask.any():
            continue

        actual = float(df[mask]["close"].iloc[0])
        pred   = float(row["pred_price"])
        err    = pred - actual
        abs_err = abs(err)
        pct_err = abs_err / actual * 100

        error_rows.append({
            "date"          : date_str,
            "snapshot_time" : snapshot_time,
            "company"       : company,
            "pred_time"     : pred_t,
            "predicted"     : round(pred, 4),
            "actual"        : round(actual, 4),
            "error"         : round(err, 4),
            "abs_error"     : round(abs_err, 4),
            "pct_error"     : round(pct_err, 4),
        })
        log.info(f"  Error {company}: pred=₹{pred:.2f} actual=₹{actual:.2f} err=₹{err:+.2f}")

    if error_rows:
        err_df  = pd.DataFrame(error_rows)
        write_h = not ERRORS_PATH.exists()
        err_df.to_csv(ERRORS_PATH, mode="a", header=write_h, index=False)
        log.info(f"Errors logged: {len(error_rows)} companies")


# ── Append to master CSV ───────────────────────────────────────────────────────
def append_to_csv(all_rows: list):
    df      = pd.DataFrame(all_rows)
    write_h = not CSV_PATH.exists()
    df.to_csv(CSV_PATH, mode="a", header=write_h, index=False)
    log.info(f"Saved {len(all_rows)} rows to {CSV_PATH.name}")


# ── One full snapshot round ────────────────────────────────────────────────────
def run_snapshot_round(snapshot_dt: datetime):
    log.info(f"\n{'='*60}")
    log.info(f"SNAPSHOT ROUND: {snapshot_dt.strftime('%Y-%m-%d %H:%M')} IST")
    log.info(f"{'='*60}")

    # Filter to only companies with trained models
    available = [c for c in TEST_COMPANIES
                 if (MODELS_DIR / f"{c}_best.pth").exists()]
    log.info(f"Companies with models: {len(available)} / {len(TEST_COMPANIES)}")

    all_rows = []
    for company in available:
        try:
            rows = snapshot_company(company, snapshot_dt)
            if rows:
                all_rows.extend(rows)
        except Exception as e:
            log.error(f"  ERROR {company}: {e}")

    if all_rows:
        append_to_csv(all_rows)

    # Calculate errors from 15 mins ago
    calculate_errors(snapshot_dt)

    log.info(f"Round complete: {len(all_rows)//15} companies captured")


# ── Scheduler ─────────────────────────────────────────────────────────────────
def wait_until(target_dt: datetime):
    now = datetime.now(IST)
    wait_secs = (target_dt - now).total_seconds()
    if wait_secs > 0:
        log.info(f"Waiting {wait_secs/60:.1f} min until {target_dt.strftime('%H:%M')} IST...")
        time.sleep(wait_secs)


def get_next_snapshot_times(date: datetime) -> list:
    """Returns all 15-min snapshot times for a trading day."""
    times = []
    start = date.replace(hour=9, minute=30, second=0, microsecond=0)  # first snapshot at 9:30
    end   = date.replace(hour=15, minute=30, second=0, microsecond=0)
    t     = start
    while t <= end:
        times.append(t)
        t += timedelta(minutes=INTERVAL_MINUTES)
    return times


def main():
    log.info("=" * 60)
    log.info("CARD AUTO-TESTING SCRIPT")
    log.info(f"Companies : {len(TEST_COMPANIES)}")
    log.info(f"Interval  : every {INTERVAL_MINUTES} minutes")
    log.info(f"Output    : {OUTPUT_DIR}")
    log.info("=" * 60)

    # Pre-load all models
    log.info("\nPre-loading models...")
    loaded = 0
    for c in TEST_COMPANIES:
        if get_model(c) is not None:
            loaded += 1
    log.info(f"Loaded {loaded} / {len(TEST_COMPANIES)} models\n")

    # Install kaleido check
    try:
        import kaleido
        log.info("kaleido found — screenshots enabled")
    except ImportError:
        log.warning("kaleido not found — screenshots disabled. Run: pip install kaleido")

    while True:
        now  = datetime.now(IST)
        today_snapshots = get_next_snapshot_times(
            now.replace(hour=0, minute=0, second=0, microsecond=0)
        )

        # Find next snapshot in the future
        future = [t for t in today_snapshots if t > now]

        if not future:
            # All snapshots done for today — wait until tomorrow 9:30
            tomorrow = (now + timedelta(days=1)).replace(
                hour=9, minute=29, second=0, microsecond=0
            )
            log.info(f"All done for today. Waiting until tomorrow {tomorrow.strftime('%d %b %H:%M')} IST")
            wait_until(tomorrow)
            continue

        # Skip weekends
        if now.weekday() >= 5:
            next_monday = now + timedelta(days=(7 - now.weekday()))
            next_monday = next_monday.replace(hour=9, minute=29, second=0, microsecond=0)
            log.info(f"Weekend — waiting until {next_monday.strftime('%A %d %b %H:%M')}")
            wait_until(next_monday)
            continue

        next_snap = future[0]
        wait_until(next_snap)
        run_snapshot_round(next_snap)


if __name__ == "__main__":
    main()