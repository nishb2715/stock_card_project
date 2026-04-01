"""
PHASE 2 - TRAIN ALL COMPANIES (Overnight Run)
==============================================
Trains CARD models for all 103 verified companies sequentially.

Features:
  - Skips companies that already have a best checkpoint
  - Resumes interrupted training from latest checkpoint
  - Saves a master progress log after each company
  - Prints ETA so you know when it'll finish
  - Catches per-company errors without stopping the whole run
  - Final summary table of all results

Run with:
    python src/phase2_train_all.py

Options:
    python src/phase2_train_all.py --epochs 50
    python src/phase2_train_all.py --skip-done     (skip already trained)
    python src/phase2_train_all.py --companies ABB RELIANCE_minute TCS_minute
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.phase2_train_single import train_company, cfg as train_cfg


_ROOT         = Path(__file__).parent.parent
VERIFIED_FILE = _ROOT / "results" / "verified_companies.txt"
RESULTS_DIR   = _ROOT / "results"
MODELS_DIR    = _ROOT / "models"
LOGS_DIR      = _ROOT / "logs"

MASTER_LOG    = RESULTS_DIR / "training_master_log.csv"


def load_verified_companies():
    if not VERIFIED_FILE.exists():
        print(f"[ERROR] {VERIFIED_FILE} not found — run Phase 1 first")
        sys.exit(1)
    with open(VERIFIED_FILE) as f:
        return [l.strip() for l in f if l.strip()]


def already_trained(company: str) -> bool:
    """Check if best checkpoint exists for this company."""
    return (MODELS_DIR / f"{company}_best.pth").exists()


def load_master_log() -> list:
    """Load existing master log if it exists."""
    if MASTER_LOG.exists():
        df = pd.read_csv(MASTER_LOG)
        return df.to_dict('records')
    return []


def save_master_log(records: list):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(MASTER_LOG, index=False)


def format_eta(seconds: float) -> str:
    if seconds < 0:
        return "unknown"
    td = timedelta(seconds=int(seconds))
    hours, rem = divmod(td.seconds, 3600)
    mins = rem // 60
    if td.days > 0:
        return f"{td.days}d {hours}h {mins}m"
    elif hours > 0:
        return f"{hours}h {mins}m"
    else:
        return f"{mins}m"


def print_summary(records: list):
    if not records:
        return

    ok      = [r for r in records if r.get('status') == 'OK']
    skipped = [r for r in records if r.get('status') == 'ALREADY_DONE']
    failed  = [r for r in records if r.get('status') not in ('OK', 'ALREADY_DONE')]

    print("\n" + "=" * 70)
    print("  TRAINING COMPLETE — FINAL SUMMARY")
    print("=" * 70)
    print(f"  ✓  Trained    : {len(ok)}")
    print(f"  ⟳  Skipped    : {len(skipped)}  (already had best checkpoint)")
    print(f"  ✗  Failed     : {len(failed)}")

    if ok:
        mse_vals = [r['test_mse'] for r in ok if 'test_mse' in r]
        mae_vals = [r['test_mae'] for r in ok if 'test_mae' in r]
        if mse_vals:
            print(f"\n  Test MSE  →  mean={sum(mse_vals)/len(mse_vals):.4f}  "
                  f"min={min(mse_vals):.4f}  max={max(mse_vals):.4f}")
            print(f"  Test MAE  →  mean={sum(mae_vals)/len(mae_vals):.4f}  "
                  f"min={min(mae_vals):.4f}  max={max(mae_vals):.4f}")

        # Top 5 best performing
        ok_sorted = sorted(ok, key=lambda r: r.get('test_mse', 999))
        print(f"\n  Top 5 (lowest Test MSE):")
        for r in ok_sorted[:5]:
            print(f"    {r['company']:<35} MSE={r['test_mse']:.4f}  MAE={r['test_mae']:.4f}")

        # Bottom 5
        print(f"\n  Bottom 5 (highest Test MSE):")
        for r in ok_sorted[-5:]:
            print(f"    {r['company']:<35} MSE={r['test_mse']:.4f}  MAE={r['test_mae']:.4f}")

    if failed:
        print(f"\n  Failed companies:")
        for r in failed:
            print(f"    • {r['company']:<35} {r.get('status','?')}")

    print(f"\n  Full results: {MASTER_LOG}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description='Train all CARD models overnight')
    parser.add_argument('--epochs',     type=int, default=50,
                        help='Max epochs per company (default: 50)')
    parser.add_argument('--skip-done',  action='store_true',
                        help='Skip companies that already have best checkpoint')
    parser.add_argument('--companies',  nargs='+', default=None,
                        help='Train only specific companies (space separated)')
    args = parser.parse_args()

    # ── Setup ──────────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    all_companies = load_verified_companies()

    if args.companies:
        companies = [c for c in args.companies if c in all_companies]
        missing   = [c for c in args.companies if c not in all_companies]
        if missing:
            print(f"[WARN] Not in verified list: {missing}")
    else:
        companies = all_companies

    # Load existing results
    existing_records = load_master_log()
    done_set = {r['company'] for r in existing_records
                if r.get('status') in ('OK', 'ALREADY_DONE')}

    print("=" * 70)
    print("  PHASE 2 — OVERNIGHT TRAINING RUN")
    print("=" * 70)
    print(f"  Started       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Companies     : {len(companies)}")
    print(f"  Max epochs    : {args.epochs}")
    print(f"  Already done  : {len(done_set)}")
    print(f"  Device        : {'CUDA' if __import__('torch').cuda.is_available() else 'CPU'}")
    print()

    records      = list(existing_records)
    done_companies = set(r['company'] for r in records)

    times_per_company = []
    run_start = time.time()

    for i, company in enumerate(companies, 1):
        # Skip if already done and --skip-done flag set
        if args.skip_done and already_trained(company):
            print(f"[{i:03d}/{len(companies)}] ⟳  {company:<35} SKIPPING (checkpoint exists)")
            if company not in done_companies:
                records.append({'company': company, 'status': 'ALREADY_DONE'})
                done_companies.add(company)
                save_master_log(records)
            continue

        # ETA calculation
        if times_per_company:
            avg_time   = sum(times_per_company) / len(times_per_company)
            remaining  = avg_time * (len(companies) - i + 1)
            eta_str    = format_eta(remaining)
            finish_at  = datetime.now() + timedelta(seconds=remaining)
            print(f"\n  ETA: ~{eta_str}  (finish ~{finish_at.strftime('%H:%M %d %b')})")

        print(f"\n[{i:03d}/{len(companies)}] ▶  {company}")

        t0 = time.time()
        try:
            result = train_company(
                company = company,
                epochs  = args.epochs,
                resume  = True
            )
        except Exception as e:
            result = {
                'company'  : company,
                'status'   : f'EXCEPTION: {str(e)[:100]}',
                'traceback': traceback.format_exc()
            }
            print(f"\n  [ERROR] {company}: {e}")
            traceback.print_exc()

        elapsed = time.time() - t0
        times_per_company.append(elapsed)
        result['wall_time_min'] = round(elapsed / 60, 2)

        # Update records
        records = [r for r in records if r['company'] != company]
        records.append(result)
        done_companies.add(company)
        save_master_log(records)

        status_icon = '✓' if result.get('status') == 'OK' else '✗'
        print(f"\n  {status_icon} {company} done in {elapsed/60:.1f} min  "
              f"| MSE={result.get('test_mse','?')}  MAE={result.get('test_mae','?')}")

    print_summary(records)
    total = time.time() - run_start
    print(f"\n  Total wall time: {format_eta(total)}")


if __name__ == "__main__":
    main()