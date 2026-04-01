"""
PHASE 1 - STEP 1: DATA EXPLORATION
====================================
Run this FIRST after downloading the dataset.
This script will:
- Scan all CSV files in data/raw/
- Print shape, columns, date range, missing values for each company
- Generate a summary report saved to results/exploration_report.csv
- Flag any problematic files

Run with:
    python src/phase1_step1_explore.py
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
RAW_DATA_DIR  = Path("data/raw")          # where your CSVs are
RESULTS_DIR   = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Minimum number of rows a file must have to be usable
# 375 mins/day × 200 trading days = 75,000 rows minimum (roughly 1 year of data)
MIN_ROWS_REQUIRED = 10_000

# Expected columns (lowercase)
EXPECTED_COLS = ['date', 'open', 'high', 'low', 'close', 'volume']


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

def load_csv_smart(filepath: Path) -> pd.DataFrame:
    """
    Tries to load a CSV smartly regardless of minor formatting differences.
    Handles: different date column names, extra columns, etc.
    """
    df = pd.read_csv(filepath)

    # Lowercase all column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Rename common variants of date column
    date_aliases = ['datetime', 'timestamp', 'time', 'date']
    for alias in date_aliases:
        if alias in df.columns and alias != 'date':
            df.rename(columns={alias: 'date'}, inplace=True)
            break

    return df


def analyze_single_file(filepath: Path) -> dict:
    """
    Analyzes one company CSV and returns a summary dictionary.
    """
    company = filepath.stem  # filename without extension = company name
    result  = {'company': company, 'file': filepath.name, 'status': 'OK'}

    try:
        df = load_csv_smart(filepath)

        # ── Column check ──────────────────────────────────────────────────
        missing_cols = [c for c in EXPECTED_COLS if c not in df.columns]
        extra_cols   = [c for c in df.columns if c not in EXPECTED_COLS]
        result['missing_columns'] = str(missing_cols) if missing_cols else 'None'
        result['extra_columns']   = str(extra_cols)   if extra_cols   else 'None'

        if missing_cols:
            result['status'] = f'MISSING_COLS: {missing_cols}'
            result['rows']   = len(df)
            return result

        # ── Basic shape ───────────────────────────────────────────────────
        result['rows']    = len(df)
        result['columns'] = len(df.columns)

        # ── Parse datetime ────────────────────────────────────────────────
        df['date'] = pd.to_datetime(df['date'], infer_datetime_format=True)
        df         = df.sort_values('date').reset_index(drop=True)

        result['start_date']   = str(df['date'].min())
        result['end_date']     = str(df['date'].max())
        result['date_range_days'] = (df['date'].max() - df['date'].min()).days

        # ── Trading hours check ──────────────────────────────────────────
        # NSE trades 9:15 AM to 3:30 PM IST = 375 minutes per day
        df['hour']      = df['date'].dt.hour
        df['minute']    = df['date'].dt.minute
        result['min_hour'] = int(df['hour'].min())
        result['max_hour'] = int(df['hour'].max())

        # ── Missing value analysis ────────────────────────────────────────
        numeric_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in numeric_cols:
            null_count = df[col].isnull().sum()
            zero_count = (df[col] == 0).sum()
            result[f'{col}_nulls']  = int(null_count)
            result[f'{col}_zeros']  = int(zero_count)

        result['total_nulls'] = int(df[EXPECTED_COLS[1:]].isnull().sum().sum())

        # ── Duplicate timestamps ──────────────────────────────────────────
        dup_count = df['date'].duplicated().sum()
        result['duplicate_timestamps'] = int(dup_count)

        # ── Gap analysis: missing minutes ─────────────────────────────────
        # Sort and compute time deltas between consecutive rows
        deltas          = df['date'].diff().dropna()
        normal_delta    = pd.Timedelta('1 min')
        gaps            = deltas[deltas > normal_delta * 2]   # gaps > 2 min
        result['gaps_count'] = int(len(gaps))

        # ── Price sanity check ────────────────────────────────────────────
        # High should always >= Low, Close should be between High and Low
        bad_hl    = (df['high'] < df['low']).sum()
        bad_close = ((df['close'] > df['high']) | (df['close'] < df['low'])).sum()
        result['bad_high_low_rows']   = int(bad_hl)
        result['bad_close_rows']      = int(bad_close)

        # ── Price stats ───────────────────────────────────────────────────
        result['close_mean']  = round(float(df['close'].mean()),  2)
        result['close_std']   = round(float(df['close'].std()),   2)
        result['close_min']   = round(float(df['close'].min()),   2)
        result['close_max']   = round(float(df['close'].max()),   2)
        result['volume_mean'] = round(float(df['volume'].mean()), 0)

        # ── Usability flag ────────────────────────────────────────────────
        if result['rows'] < MIN_ROWS_REQUIRED:
            result['status'] = f'TOO_FEW_ROWS ({result["rows"]} < {MIN_ROWS_REQUIRED})'
        elif result['total_nulls'] > result['rows'] * 0.05:   # >5% nulls
            result['status'] = 'HIGH_NULL_RATE'
        elif bad_hl > 100 or bad_close > 100:
            result['status'] = 'PRICE_SANITY_FAIL'
        else:
            result['status'] = 'OK'

    except Exception as e:
        result['status'] = f'ERROR: {str(e)}'

    return result


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  PHASE 1 - STEP 1: DATASET EXPLORATION")
    print("=" * 65)

    # ── Find all CSV files ─────────────────────────────────────────────────
    if not RAW_DATA_DIR.exists():
        print(f"\n[ERROR] Directory not found: {RAW_DATA_DIR}")
        print("  → Please download the dataset first (see DOWNLOAD_DATA.md)")
        return

    csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))

    if not csv_files:
        print(f"\n[ERROR] No CSV files found in {RAW_DATA_DIR}")
        print("  → Make sure you unzipped the dataset into data/raw/")
        return

    print(f"\nFound {len(csv_files)} CSV files\n")

    # ── Analyze each file ──────────────────────────────────────────────────
    all_results = []
    ok_companies      = []
    problem_companies = []

    for i, filepath in enumerate(csv_files, 1):
        print(f"[{i:03d}/{len(csv_files)}] Analyzing: {filepath.name:<30}", end='')
        result = analyze_single_file(filepath)
        all_results.append(result)

        if result['status'] == 'OK':
            ok_companies.append(result['company'])
            print(f"  ✓  rows={result.get('rows','?'):>8,}  "
                  f"range={result.get('date_range_days','?')} days")
        else:
            problem_companies.append(result['company'])
            print(f"  ✗  STATUS: {result['status']}")

    # ── Save full report ───────────────────────────────────────────────────
    report_df = pd.DataFrame(all_results)
    report_path = RESULTS_DIR / "exploration_report.csv"
    report_df.to_csv(report_path, index=False)

    # ── Save list of good companies ────────────────────────────────────────
    good_path = RESULTS_DIR / "good_companies.txt"
    with open(good_path, 'w') as f:
        f.write('\n'.join(ok_companies))

    bad_path = RESULTS_DIR / "problem_companies.txt"
    with open(bad_path, 'w') as f:
        f.write('\n'.join(problem_companies))

    # ── Print Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  EXPLORATION SUMMARY")
    print("=" * 65)
    print(f"  Total companies scanned  : {len(csv_files)}")
    print(f"  ✓  Usable (status=OK)    : {len(ok_companies)}")
    print(f"  ✗  Problematic           : {len(problem_companies)}")

    if problem_companies:
        print(f"\n  Problematic companies:")
        for pc in problem_companies:
            row = next(r for r in all_results if r['company'] == pc)
            print(f"    • {pc:30s} → {row['status']}")

    print(f"\n  Reports saved to:")
    print(f"    → {report_path}")
    print(f"    → {good_path}")
    print(f"    → {bad_path}")
    print(f"\n  Next step → Run: python src/phase1_step2_preprocess.py")
    print("=" * 65)


if __name__ == "__main__":
    main()