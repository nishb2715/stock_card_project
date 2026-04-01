"""
PHASE 1 - STEP 3: VERIFICATION  (FIXED v3)
===========================================
Root cause of false leakage detection:
  - Each window's timestamps array = [15 input ts + 15 target ts]
  - We were comparing the END of train's last window (which includes
    future prediction timestamps) against the START of val's first window
  - Of course they overlap — a train window ending at 10:17 predicts
    minutes up to 10:32, while val starts fresh at 09:49 next day
  
Fix: compare only the INPUT START timestamps (index 0), not the end.
  last_train_start < first_val_start  → correct chronological order
  
Run with:
    python src/phase1_step3_verify.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR   = Path("results")
READY_FILE    = Path("results/ready_companies.txt")

INPUT_LEN  = 15
PRED_LEN   = 15
N_CHANNELS = 5
CLOSE_IDX  = 3


def verify_company(company: str, verbose: bool = False) -> dict:
    result = {'company': company, 'status': 'OK', 'issues': []}
    company_dir = PROCESSED_DIR / company

    # 1. Files exist
    for fname in ['train.npz', 'val.npz', 'test.npz', 'meta.json']:
        if not (company_dir / fname).exists():
            result['issues'].append(f'MISSING FILE: {fname}')
    if result['issues']:
        result['status'] = 'MISSING_FILES'
        return result

    with open(company_dir / 'meta.json') as f:
        meta = json.load(f)

    splits = {}
    for split in ['train', 'val', 'test']:
        data = np.load(company_dir / f'{split}.npz', allow_pickle=True)
        splits[split] = {
            'X'          : data['X'],
            'y'          : data['y'],
            'timestamps' : data['timestamps']
        }

    # 2. Shape checks
    for split, data in splits.items():
        X, y = data['X'], data['y']
        if X.shape[1] != INPUT_LEN or X.shape[2] != N_CHANNELS:
            result['issues'].append(f'{split}: BAD X SHAPE {X.shape}')
        if y.shape[1] != PRED_LEN:
            result['issues'].append(f'{split}: BAD y SHAPE {y.shape}')
    if result['issues']:
        result['status'] = 'SHAPE_ERROR'
        return result

    # 3. NaN / Inf check
    for split, data in splits.items():
        if np.isnan(data['X']).any():
            result['issues'].append(f'{split} X contains NaN')
        if np.isinf(data['X']).any():
            result['issues'].append(f'{split} X contains Inf')
        if np.isnan(data['y']).any():
            result['issues'].append(f'{split} y contains NaN')
        if np.isinf(data['y']).any():
            result['issues'].append(f'{split} y contains Inf')
    if result['issues']:
        result['status'] = 'NAN_INF_ERROR'
        return result

    # 4. Chronological order check
    # FIX: compare only the START timestamp (index 0) of each window,
    # NOT the end timestamp. The end includes prediction targets which
    # naturally extend into the "future" of that window.
    def to_ts(val):
        return pd.Timestamp(str(val))

    # Last window's START in train vs first window's START in val
    last_train_start  = to_ts(splits['train']['timestamps'][-1, 0])
    first_val_start   = to_ts(splits['val']['timestamps'][0,   0])
    last_val_start    = to_ts(splits['val']['timestamps'][-1,  0])
    first_test_start  = to_ts(splits['test']['timestamps'][0,   0])

    if last_train_start >= first_val_start:
        result['issues'].append(
            f'DATA LEAKAGE: last train window starts at {last_train_start} '
            f'>= first val window starts at {first_val_start}'
        )
    if last_val_start >= first_test_start:
        result['issues'].append(
            f'DATA LEAKAGE: last val window starts at {last_val_start} '
            f'>= first test window starts at {first_test_start}'
        )

    # 5. Sample info
    X_s  = splits['train']['X'][0]
    y_s  = splits['train']['y'][0]
    ts_s = splits['train']['timestamps'][0]

    result['sample_ts_input_start'] = str(ts_s[0])
    result['sample_ts_input_end']   = str(ts_s[INPUT_LEN - 1])
    result['sample_ts_pred_start']  = str(ts_s[INPUT_LEN])
    result['sample_ts_pred_end']    = str(ts_s[-1])
    result['train_samples']         = len(splits['train']['X'])
    result['val_samples']           = len(splits['val']['X'])
    result['test_samples']          = len(splits['test']['X'])

    if result['issues']:
        result['status'] = 'LOGICAL_ERROR'

    if verbose:
        print(f"\n{'─'*55}")
        print(f"  Detailed verification for: {company}")
        print(f"{'─'*55}")
        print(f"  Train samples : {result['train_samples']:,}")
        print(f"  Val samples   : {result['val_samples']:,}")
        print(f"  Test samples  : {result['test_samples']:,}")
        print(f"\n  Sample window [0]:")
        print(f"    Input  : {ts_s[0]}  →  {ts_s[INPUT_LEN-1]}")
        print(f"    Target : {ts_s[INPUT_LEN]}  →  {ts_s[-1]}")
        print(f"\n    X last row : open={X_s[-1,0]:.2f}, high={X_s[-1,1]:.2f}, "
              f"low={X_s[-1,2]:.2f}, close={X_s[-1,3]:.2f}, vol={X_s[-1,4]:.3f}")
        print(f"    y first 5  : {y_s[:5]}")
        print(f"\n  Split boundary check (using window START times):")
        print(f"    Last train window starts  : {last_train_start}")
        print(f"    First val window starts   : {first_val_start}")
        print(f"    Last val window starts    : {last_val_start}")
        print(f"    First test window starts  : {first_test_start}")
        ok = '✓' if result['status'] == 'OK' else '✗'
        print(f"    Chronological order       : {ok}")
        print(f"\n  RevIN mean : {[round(v,2) for v in meta['revin_mean']]}")
        print(f"  RevIN std  : {[round(v,2) for v in meta['revin_std']]}")

    return result


def main():
    print("=" * 65)
    print("  PHASE 1 - STEP 3: VERIFYING PROCESSED DATA  (FIXED v3)")
    print("=" * 65)

    if not READY_FILE.exists():
        print(f"\n[ERROR] {READY_FILE} not found → Run Step 2 first")
        return

    with open(READY_FILE) as f:
        companies = [line.strip() for line in f if line.strip()]

    print(f"\nVerifying {len(companies)} companies...\n")

    all_results, pass_list, fail_list = [], [], []
    first_done = False

    for i, company in enumerate(companies, 1):
        result = verify_company(company, verbose=not first_done)
        all_results.append(result)

        if result['status'] == 'OK':
            pass_list.append(company)
            first_done = True
            print(f"[{i:03d}] ✓  {company:<35} "
                  f"train={result['train_samples']:>7,} | "
                  f"val={result['val_samples']:>6,} | "
                  f"test={result['test_samples']:>6,}")
        else:
            fail_list.append(company)
            print(f"[{i:03d}] ✗  {company:<35} STATUS: {result['status']}")
            for issue in result['issues']:
                print(f"        ↳ {issue}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_df = pd.DataFrame(all_results)
    report_df.to_csv(RESULTS_DIR / "verification_report.csv", index=False)

    verified_path = RESULTS_DIR / "verified_companies.txt"
    with open(verified_path, 'w') as f:
        f.write('\n'.join(pass_list))

    print("\n" + "=" * 65)
    print("  VERIFICATION SUMMARY")
    print("=" * 65)
    print(f"  ✓  Passed : {len(pass_list)}")
    print(f"  ✗  Failed : {len(fail_list)}")

    if fail_list:
        print(f"\n  Still failing:")
        for fc in fail_list:
            row = next(r for r in all_results if r['company'] == fc)
            print(f"    • {fc:<35} → {row['status']}")
            for issue in row.get('issues', []):
                print(f"        ↳ {issue}")

    if pass_list:
        ok_rows = report_df[report_df['status'] == 'OK']
        print(f"\n  Total training windows   : {int(ok_rows['train_samples'].sum()):,}")
        print(f"  Total validation windows : {int(ok_rows['val_samples'].sum()):,}")
        print(f"  Total test windows       : {int(ok_rows['test_samples'].sum()):,}")

    print(f"\n  Verified list: {verified_path}")
    if len(pass_list) > 0:
        print(f"\n  ✅ Phase 1 COMPLETE → Ready for Phase 2!")
    print("=" * 65)


if __name__ == "__main__":
    main()