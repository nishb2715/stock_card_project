"""
PHASE 1 - STEP 4: VISUAL SANITY CHECK (OPTIONAL BUT RECOMMENDED)
=================================================================
Plots sample windows from processed data so you can visually confirm
the preprocessing looks right before spending time training models.

Creates plots in results/visual_checks/

Run with:
    python src/phase1_step4_visualize.py
    python src/phase1_step4_visualize.py --company RELIANCE  # specific company
"""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')   # headless (no display needed)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from pathlib import Path


PROCESSED_DIR   = Path("data/processed")
RESULTS_DIR     = Path("results")
VISUAL_DIR      = RESULTS_DIR / "visual_checks"
VERIFIED_FILE   = RESULTS_DIR / "verified_companies.txt"

FEATURE_COLS    = ['open', 'high', 'low', 'close', 'volume']
COLORS          = ['#2196F3', '#4CAF50', '#F44336', '#FF9800', '#9C27B0']


def plot_company(company: str, n_samples: int = 3):
    """
    For a given company, plots n_samples random windows showing:
    - Top row: All 5 channels (OHLCV) in the INPUT window
    - Bottom row: Actual close price for INPUT + TARGET (ground truth)
    """
    company_dir = PROCESSED_DIR / company
    data = np.load(company_dir / 'train.npz', allow_pickle=True)
    X    = data['X']          # (N, INPUT_LEN, 5)
    y    = data['y']          # (N, PRED_LEN)
    ts   = data['timestamps'] # (N, INPUT_LEN + PRED_LEN)

    with open(company_dir / 'meta.json') as f:
        meta = json.load(f)

    input_len = meta['input_len']
    pred_len  = meta['pred_len']

    VISUAL_DIR.mkdir(parents=True, exist_ok=True)
    save_path = VISUAL_DIR / f"{company}_sample_windows.png"

    fig, axes = plt.subplots(
        n_samples * 2, 1,
        figsize=(14, 4 * n_samples * 2),
        constrained_layout=True
    )
    fig.suptitle(f'{company} — Sample Training Windows', fontsize=14, fontweight='bold')

    # Pick n_samples evenly spread across data
    indices = np.linspace(0, len(X) - 1, n_samples, dtype=int)

    for sample_i, idx in enumerate(indices):
        x_window  = X[idx]    # (INPUT_LEN, 5)
        y_window  = y[idx]    # (PRED_LEN,)
        ts_window = ts[idx]   # (INPUT_LEN + PRED_LEN,) strings

        # Parse timestamps
        all_ts = pd.to_datetime(ts_window)
        input_ts  = all_ts[:input_len]
        target_ts = all_ts[input_len:]

        # ── Row 1: All channels in input window ───────────────────────────
        ax1 = axes[sample_i * 2]
        for ch_i, (col, color) in enumerate(zip(FEATURE_COLS[:-1], COLORS[:-1])):
            ax1.plot(input_ts, x_window[:, ch_i], label=col, color=color, linewidth=1.5)
        ax1.set_title(f'Sample {sample_i+1}: Input Window  '
                      f'({ts_window[0]}  →  {ts_window[input_len-1]})',
                      fontsize=10)
        ax1.set_ylabel('Price (normalized)')
        ax1.legend(loc='upper right', fontsize=8)
        ax1.tick_params(axis='x', rotation=30)
        ax1.grid(alpha=0.3)

        # Volume on twin axis
        ax1v = ax1.twinx()
        ax1v.bar(input_ts, x_window[:, 4], alpha=0.2, color=COLORS[4], label='volume')
        ax1v.set_ylabel('Volume (log scale)', color=COLORS[4])
        ax1v.tick_params(axis='y', labelcolor=COLORS[4])

        # ── Row 2: Close price  INPUT → TARGET ───────────────────────────
        ax2 = axes[sample_i * 2 + 1]

        # Input close (blue solid)
        close_input = x_window[:, 3]   # close is index 3
        ax2.plot(input_ts, close_input,
                 color='#2196F3', linewidth=2, label='Close (input)', zorder=3)

        # Target close (orange dashed)
        ax2.plot(target_ts, y_window,
                 color='#FF9800', linewidth=2, linestyle='--',
                 label='Close (target / ground truth)', zorder=3)

        # Mark the boundary
        ax2.axvline(x=input_ts[-1], color='gray', linestyle=':', linewidth=1.5,
                    label='Input | Target boundary')

        ax2.fill_between(input_ts,  close_input, alpha=0.1, color='#2196F3')
        ax2.fill_between(target_ts, y_window,    alpha=0.1, color='#FF9800')

        ax2.set_title(f'Close: Input {input_len} min → Predict {pred_len} min',
                      fontsize=10)
        ax2.set_ylabel('Close Price (log-vol normalized)')
        ax2.legend(loc='upper right', fontsize=8)
        ax2.tick_params(axis='x', rotation=30)
        ax2.grid(alpha=0.3)

    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  → Saved: {save_path}")


def plot_data_split_overview(company: str):
    """
    Shows Train/Val/Test split timeline for one company.
    """
    company_dir = PROCESSED_DIR / company
    save_path   = VISUAL_DIR / f"{company}_data_split.png"

    fig, ax = plt.subplots(figsize=(14, 3))

    for split, color, y_pos in [('train', '#4CAF50', 0.6),
                                  ('val',   '#FF9800', 0.5),
                                  ('test',  '#F44336', 0.4)]:
        data = np.load(company_dir / f'{split}.npz', allow_pickle=True)
        ts   = data['timestamps']
        start = pd.to_datetime(ts[0,  0])
        end   = pd.to_datetime(ts[-1, -1])
        ax.barh(y_pos, (end - start).days, left=start.toordinal(),
                height=0.08, color=color, alpha=0.8, label=f'{split} ({len(ts):,} samples)')
        ax.text(start.toordinal(), y_pos + 0.05,
                f'{split}\n{start.date()} → {end.date()}',
                fontsize=8, va='bottom')

    ax.set_title(f'{company} — Data Split Overview', fontweight='bold')
    ax.set_yticks([])
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  → Saved: {save_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--company', type=str, default=None,
                        help='Company to visualize. Default: first 3 verified companies')
    parser.add_argument('--n_samples', type=int, default=3,
                        help='Number of sample windows to plot per company')
    args = parser.parse_args()

    if not VERIFIED_FILE.exists():
        print("Run phase1_step3_verify.py first")
        return

    with open(VERIFIED_FILE) as f:
        all_companies = [l.strip() for l in f if l.strip()]

    if args.company:
        companies = [args.company]
    else:
        companies = all_companies[:3]   # plot first 3 by default

    VISUAL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nGenerating visual checks for: {companies}\n")

    for company in companies:
        print(f"  Plotting {company}...")
        try:
            plot_company(company, n_samples=args.n_samples)
            plot_data_split_overview(company)
        except Exception as e:
            print(f"  ✗  {company}: {e}")

    print(f"\n✓ All plots saved in: {VISUAL_DIR}/")
    print(f"\n  Phase 1 is fully complete!")
    print(f"  → Move on to Phase 2: python src/phase2_train_single.py --company <NAME>")


if __name__ == "__main__":
    main()