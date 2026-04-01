# CARD — Stock Price Forecasting on Nifty 100

> **Channel Aligned Robust Blend Transformer (CARD)** adapted for short-term Indian stock market forecasting.  
> Original paper: [CARD: Channel Aligned Robust Blend Transformer for Time Series Forecasting](https://arxiv.org/abs/2305.07622) — ICLR 2024

---

## What This Project Does

Takes the last **15 minutes** of OHLCV (Open, High, Low, Close, Volume) data for any Nifty 100 stock and predicts the next **15 minutes** of close prices — one prediction per minute, 15 steps ahead.

- Trained **103 separate models**, one per company
- Fetches **live NSE data** via Yahoo Finance and runs real-time inference
- Automated testing script captures predictions every 15 minutes across the trading day
- Streamlit dashboard shows actual vs predicted prices as racing lines

---

## Tech Stack

### Machine Learning
| Component | Technology |
|-----------|------------|
| Model architecture | PyTorch 2.x — custom CARD Transformer |
| Attention mechanism | Dual attention: token (temporal) + channel (cross-variable) |
| Normalization | RevIN — Reversible Instance Normalization (per-sample) |
| Loss function | Signal Decay Loss (Eq. 12, ICLR 2024) — weights near-future steps higher |
| Training | Mixed precision (AMP), cosine LR schedule, early stopping |
| GPU acceleration | CUDA (NVIDIA GeForce RTX 4050 Laptop GPU) |

### Data Pipeline
| Component | Technology |
|-----------|------------|
| Dataset | Kaggle — Nifty 100 Stocks 1-min OHLCV (2015–2024) |
| Data processing | Pandas, NumPy |
| Live data | yfinance (Yahoo Finance API — NSE tickers) |
| Storage | NumPy .npz compressed arrays (63M+ windows) |
| Volume transform | log1p normalization |
| Windowing | Sliding window — 15 input + 15 target, stride=1 |
| Train/Val/Test split | 70/15/15 chronological (no shuffle, no data leakage) |

### Application
| Component | Technology |
|-----------|------------|
| Web app | Streamlit |
| Charts | Plotly (interactive) |
| Screenshot export | Kaleido |
| Automated testing | Custom scheduler (Python) — every 15 min during market hours |
| Report generation | Self-contained HTML with embedded charts and screenshots |

### Environment
| Component | Technology |
|-----------|------------|
| Language | Python 3.10 |
| Package manager | pip + venv |
| OS | Windows 11 |
| IDE | VS Code |

---

## Model Architecture

```
Input: (Batch, 5 channels, 15 timesteps)
         ↓
Patch Tokenization  (patch_len=3, stride=1) → 13 patches + 1 CLS token
         ↓
2× CARD Attention Block
    ├── Channel Attention  (across OHLCV variables, with dynamic projection)
    └── Token Attention    (across time patches, with EMA smoothing)
    └── Token Blend Module (multi-scale via head merging)
         ↓
MLP Decoder (Close channel tokens → 15 predictions)
         ↓
Output: (Batch, 15)  — next 15 min close prices (normalized)
         ↓
RevIN De-normalization → actual ₹ prices
```

**Model size:** ~57,000 parameters per company (lightweight by design)

---

## Project Structure

```
stock_card_project/
├── app.py                        ← Streamlit live forecasting app
├── auto_test.py                  ← Automated 15-min snapshot tester
├── generate_report.py            ← HTML report generator
├── requirements.txt
│
├── src/
│   ├── card_model.py             ← CARD architecture + Signal Decay Loss
│   ├── phase1_dataset.py         ← PyTorch Dataset with RevIN
│   ├── phase1_step1_explore.py   ← Data exploration & validation
│   ├── phase1_step2_preprocess.py← Preprocessing pipeline
│   ├── phase1_step3_verify.py    ← Data integrity verification
│   ├── phase1_step4_visualize.py ← Optional plots
│   ├── phase2_train_single.py    ← Train one company
│   └── phase2_train_all.py       ← Train all 103 companies overnight
│
├── data/
│   ├── raw/                      ← Raw CSVs (not tracked in git)
│   └── processed/                ← Preprocessed .npz files (not tracked)
│
├── models/                       ← Trained .pth checkpoints (not tracked)
├── logs/                         ← Training history JSON files
└── results/
    └── auto_test/
        ├── summary_report.csv    ← Per-company MAE/RMSE summary
        ├── daily_report.csv      ← Per-company per-day breakdown
        └── report.html           ← Full visual report with screenshots
```

---

## Setup & Usage

### 1. Install dependencies
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install pandas numpy streamlit plotly yfinance kaleido matplotlib scikit-learn
```

### 2. Data preparation (Phase 1)
```bash
# Place raw CSVs in data/raw/, then:
python src/phase1_step1_explore.py
python src/phase1_step2_preprocess.py
python src/phase1_step3_verify.py
```

### 3. Training (Phase 2)
```bash
# Test one company first
python src/phase2_train_single.py --company ABB --epochs 5

# Train all 103 companies overnight
python src/phase2_train_all.py --epochs 50
```

### 4. Live forecasting app
```bash
streamlit run app.py
```

### 5. Automated testing (run before 9:30 AM IST)
```bash
python auto_test.py
```

### 6. Generate report (after collecting data)
```bash
python generate_report.py
# Open results/auto_test/report.html in browser
```

---

## Results

| Metric | Value |
|--------|-------|
| Overall Live MAE | Rs. 1.42 |
| Overall Live RMSE | Rs. 2.79 |
| Companies tested | 25 |
| Trading days | 5 |
| Total snapshots | 2,752 |
| Best company MAE | Rs. 0.11 (WIPRO) |

### Top 5 Most Accurate Companies
| Rank | Company | MAE |
|------|---------|-----|
| 1 | WIPRO | Rs. 0.1109 |
| 2 | TATASTEEL | Rs. 0.1424 |
| 3 | ITC | Rs. 0.1491 |
| 4 | ADANIPOWER | Rs. 0.1565 |
| 5 | KOTAKBANK | Rs. 0.2188 |

---

## Key Design Decisions

**Why separate models per company?**  
Each stock has different volatility, price level, and trading patterns. A single shared model would need to learn all of them simultaneously. Separate models allow each one to specialize.

**Why RevIN?**  
Prices are non-stationary — ADANIPOWER at ₹150 vs BOSCH at ₹35,000. RevIN normalizes each input window by its own mean and std, making the model price-level agnostic. The normalization is reversed at inference to get real ₹ predictions.

**Why Signal Decay Loss?**  
Predicting 15 minutes ahead introduces increasing uncertainty with time. The signal decay loss weights the first predicted minute more heavily than the 15th, matching the natural difficulty of the task.

**Why 15-minute windows?**  
Short enough to capture intraday momentum patterns, long enough to give the model meaningful context. The sliding window with stride=1 maximizes training data from the available 1-minute bars.

---

## Reference

```bibtex
@inproceedings{card2024,
  title     = {CARD: Channel Aligned Robust Blend Transformer for Time Series Forecasting},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024}
}
```

---

*Minor Project — B.Tech CSE | Dataset: Kaggle Nifty 100 Stocks 1-min Data*