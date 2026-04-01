"""
PHASE 1 - STEP 2: PREPROCESSING PIPELINE (FIXED v2)
=====================================================
Fixes in this version:
  1. sorted(all_days) in create_windows() — ensures windows are created
     in chronological order so the 70/15/15 split is truly time-based
  2. fill_missing_timestamps() — drops entirely-empty days (unlisted stocks)
     and uses .ffill()/.bfill() instead of deprecated fillna(method=...)
  3. Handles the case where no rows remain after dropping bad days

Run with:
    python src/phase1_step2_preprocess.py
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple

warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

class Config:
    RAW_DATA_DIR   = Path("data/raw")
    PROCESSED_DIR  = Path("data/processed")
    RESULTS_DIR    = Path("results")
    GOOD_FILE      = Path("results/good_companies.txt")

    INPUT_LEN      = 15
    PRED_LEN       = 15
    SLIDE_STEP     = 1

    FEATURE_COLS   = ['open', 'high', 'low', 'close', 'volume']
    TARGET_COL     = 'close'
    N_CHANNELS     = 5

    TRAIN_RATIO    = 0.70
    VAL_RATIO      = 0.15
    TEST_RATIO     = 0.15

    MARKET_OPEN_H  = 9
    MARKET_OPEN_M  = 15
    MARKET_CLOSE_H = 15
    MARKET_CLOSE_M = 30

    REPLACE_ZERO_VOLUME = True


cfg = Config()


# ─────────────────────────────────────────────────────────────────────────────
# STEP A: LOAD & BASIC CLEAN
# ─────────────────────────────────────────────────────────────────────────────

def load_and_clean(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df.columns = [c.strip().lower() for c in df.columns]

    for alias in ['datetime', 'timestamp', 'time']:
        if alias in df.columns:
            df.rename(columns={alias: 'date'}, inplace=True)
            break

    df['date'] = pd.to_datetime(df['date'], infer_datetime_format=True)
    df = df.sort_values('date').reset_index(drop=True)
    df = df.drop_duplicates(subset=['date'], keep='first')

    keep = ['date'] + cfg.FEATURE_COLS
    df   = df[[c for c in keep if c in df.columns]]
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP B: FILTER TRADING HOURS
# ─────────────────────────────────────────────────────────────────────────────

def filter_trading_hours(df: pd.DataFrame) -> pd.DataFrame:
    open_total  = cfg.MARKET_OPEN_H  * 60 + cfg.MARKET_OPEN_M
    close_total = cfg.MARKET_CLOSE_H * 60 + cfg.MARKET_CLOSE_M

    mins_of_day = df['date'].dt.hour * 60 + df['date'].dt.minute

    mask = (
        (mins_of_day >= open_total) &
        (mins_of_day <= close_total) &
        (df['date'].dt.weekday < 5)
    )
    return df[mask].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP C: FILL MISSING TIMESTAMPS  (FIXED)
# ─────────────────────────────────────────────────────────────────────────────

def fill_missing_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each trading day, builds a complete 1-min grid and fills gaps.
    Days where the stock had NO valid data at all are dropped (e.g. pre-listing).
    Uses .ffill()/.bfill() — compatible with all pandas versions.
    """
    # FIX: sort days so output is chronological
    all_days   = sorted(df['date'].dt.date.unique())
    filled_dfs = []

    open_minutes  = cfg.MARKET_OPEN_H  * 60 + cfg.MARKET_OPEN_M
    close_minutes = cfg.MARKET_CLOSE_H * 60 + cfg.MARKET_CLOSE_M

    for day in all_days:
        day_df = df[df['date'].dt.date == day].copy()

        day_ts    = pd.Timestamp(day)
        full_idx  = [day_ts + pd.Timedelta(minutes=m)
                     for m in range(open_minutes, close_minutes + 1)]
        full_grid = pd.DataFrame({'date': full_idx})

        merged = full_grid.merge(day_df, on='date', how='left')

        if cfg.REPLACE_ZERO_VOLUME and 'volume' in merged.columns:
            merged.loc[merged['volume'] == 0, 'volume'] = np.nan

        # FIX 1: Drop days where the stock has NO price data at all
        if merged['close'].isna().all():
            continue

        # FIX 2: Use .ffill() / .bfill() instead of deprecated fillna(method=)
        merged[cfg.FEATURE_COLS] = merged[cfg.FEATURE_COLS].ffill()
        merged[cfg.FEATURE_COLS] = merged[cfg.FEATURE_COLS].bfill()

        # FIX 3: Drop any rows still NaN (shouldn't happen but safety net)
        merged = merged.dropna(subset=cfg.FEATURE_COLS)

        if len(merged) > 0:
            filled_dfs.append(merged)

    if not filled_dfs:
        return pd.DataFrame(columns=['date'] + cfg.FEATURE_COLS)

    return pd.concat(filled_dfs, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP D: VOLUME LOG TRANSFORM
# ─────────────────────────────────────────────────────────────────────────────

def log_transform_volume(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['volume'] = np.log1p(df['volume'])
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP E: CREATE SLIDING WINDOWS  (FIXED)
# ─────────────────────────────────────────────────────────────────────────────

def create_windows(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Creates sliding window samples, never spanning across trading days.
    FIX: iterates sorted(all_days) so windows are in chronological order.
    This is critical — the 70/15/15 split works by window index,
    so windows MUST be chronologically ordered here.
    """
    X_list, y_list, ts_list = [], [], []

    # FIX: sort days explicitly
    all_days = sorted(df['date'].dt.date.unique())

    for day in all_days:
        day_df = df[df['date'].dt.date == day].reset_index(drop=True)
        n_rows = len(day_df)
        window_total = cfg.INPUT_LEN + cfg.PRED_LEN

        if n_rows < window_total:
            continue

        values     = day_df[cfg.FEATURE_COLS].values.astype(np.float32)
        close_vals = day_df[cfg.TARGET_COL].values.astype(np.float32)
        timestamps = day_df['date'].astype(str).values

        for start in range(0, n_rows - window_total + 1, cfg.SLIDE_STEP):
            end_input = start + cfg.INPUT_LEN
            end_pred  = end_input + cfg.PRED_LEN

            X_list.append(values[start:end_input])
            y_list.append(close_vals[end_input:end_pred])
            ts_list.append(timestamps[start:end_pred])

    if not X_list:
        return np.array([]), np.array([]), np.array([])

    return (np.stack(X_list),
            np.stack(y_list),
            np.stack(ts_list))


# ─────────────────────────────────────────────────────────────────────────────
# STEP F: CHRONOLOGICAL SPLIT
# ─────────────────────────────────────────────────────────────────────────────

def chronological_split(X, y, timestamps):
    n       = len(X)
    n_train = int(n * cfg.TRAIN_RATIO)
    n_val   = int(n * cfg.VAL_RATIO)

    return (X[:n_train],           y[:n_train],           timestamps[:n_train],
            X[n_train:n_train+n_val], y[n_train:n_train+n_val], timestamps[n_train:n_train+n_val],
            X[n_train+n_val:],     y[n_train+n_val:],     timestamps[n_train+n_val:])


# ─────────────────────────────────────────────────────────────────────────────
# STEP G: RevIN STATS
# ─────────────────────────────────────────────────────────────────────────────

def compute_revin_stats(X_train: np.ndarray):
    flat = X_train.reshape(-1, X_train.shape[-1])
    mean = flat.mean(axis=0)
    std  = flat.std(axis=0) + 1e-8
    return mean, std


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE PER COMPANY
# ─────────────────────────────────────────────────────────────────────────────

def process_company(company: str) -> dict:
    filepath = cfg.RAW_DATA_DIR / f"{company}.csv"
    out_dir  = cfg.PROCESSED_DIR / company
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {'company': company, 'status': 'OK'}

    try:
        df = load_and_clean(filepath)
        summary['raw_rows'] = len(df)

        df = filter_trading_hours(df)
        summary['trading_hour_rows'] = len(df)

        df = fill_missing_timestamps(df)
        summary['after_fill_rows'] = len(df)

        if len(df) == 0:
            summary['status'] = 'EMPTY_AFTER_FILL'
            return summary

        df = log_transform_volume(df)

        X, y, timestamps = create_windows(df)

        if len(X) == 0:
            summary['status'] = 'INSUFFICIENT_DATA_FOR_WINDOWS'
            return summary

        summary['total_windows'] = len(X)

        (X_train, y_train, ts_train,
         X_val,   y_val,   ts_val,
         X_test,  y_test,  ts_test) = chronological_split(X, y, timestamps)

        summary['train_windows'] = len(X_train)
        summary['val_windows']   = len(X_val)
        summary['test_windows']  = len(X_test)

        mean, std = compute_revin_stats(X_train)

        np.savez_compressed(out_dir / "train.npz",
                            X=X_train, y=y_train, timestamps=ts_train)
        np.savez_compressed(out_dir / "val.npz",
                            X=X_val,   y=y_val,   timestamps=ts_val)
        np.savez_compressed(out_dir / "test.npz",
                            X=X_test,  y=y_test,  timestamps=ts_test)

        meta = {
            'company'       : company,
            'input_len'     : cfg.INPUT_LEN,
            'pred_len'      : cfg.PRED_LEN,
            'n_channels'    : cfg.N_CHANNELS,
            'feature_cols'  : cfg.FEATURE_COLS,
            'target_col'    : cfg.TARGET_COL,
            'raw_rows'      : summary['raw_rows'],
            'total_windows' : summary['total_windows'],
            'train_windows' : summary['train_windows'],
            'val_windows'   : summary['val_windows'],
            'test_windows'  : summary['test_windows'],
            'revin_mean'    : mean.tolist(),
            'revin_std'     : std.tolist(),
            'date_range'    : {
                'start': str(df['date'].min()),
                'end'  : str(df['date'].max())
            }
        }
        with open(out_dir / "meta.json", 'w') as f:
            json.dump(meta, f, indent=2)

    except Exception as e:
        import traceback
        summary['status'] = f'ERROR: {str(e)}'
        summary['traceback'] = traceback.format_exc()

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# RUN ALL COMPANIES
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  PHASE 1 - STEP 2: PREPROCESSING  (FIXED v2)")
    print("=" * 65)

    if not cfg.GOOD_FILE.exists():
        print(f"\n[ERROR] {cfg.GOOD_FILE} not found → Run Step 1 first")
        return

    with open(cfg.GOOD_FILE) as f:
        companies = [line.strip() for line in f if line.strip()]

    print(f"\nCompanies to process : {len(companies)}")
    print(f"Input/Pred length    : {cfg.INPUT_LEN} / {cfg.PRED_LEN} minutes")
    print(f"Split                : {cfg.TRAIN_RATIO}/{cfg.VAL_RATIO}/{cfg.TEST_RATIO}\n")

    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_summaries, ok_list, fail_list = [], [], []

    for i, company in enumerate(companies, 1):
        print(f"[{i:03d}/{len(companies)}] {company:<35}", end='')

        filepath = cfg.RAW_DATA_DIR / f"{company}.csv"
        if not filepath.exists():
            print(" ✗  FILE NOT FOUND")
            fail_list.append(company)
            all_summaries.append({'company': company, 'status': 'FILE_NOT_FOUND'})
            continue

        summary = process_company(company)
        all_summaries.append(summary)

        if summary['status'] == 'OK':
            ok_list.append(company)
            print(f" ✓  train={summary['train_windows']:>7,} | "
                  f"val={summary['val_windows']:>6,} | "
                  f"test={summary['test_windows']:>6,}")
        else:
            fail_list.append(company)
            print(f" ✗  {summary['status']}")

    import pandas as pd_local
    summary_df   = pd_local.DataFrame(all_summaries)
    summary_path = cfg.RESULTS_DIR / "preprocessing_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    ready_path = cfg.RESULTS_DIR / "ready_companies.txt"
    with open(ready_path, 'w') as f:
        f.write('\n'.join(ok_list))

    print("\n" + "=" * 65)
    print(f"  ✓  Processed OK : {len(ok_list)}")
    print(f"  ✗  Failed       : {len(fail_list)}")
    print(f"\n  Next → python src/phase1_step3_verify.py")
    print("=" * 65)


if __name__ == "__main__":
    main()