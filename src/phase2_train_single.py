"""
PHASE 2 - TRAIN SINGLE COMPANY
================================
Trains one CARD model for one company with:
  - GPU support (auto-detects CUDA)
  - Early stopping (patience=10)
  - Checkpoint saving (best val loss)
  - Resume from checkpoint
  - Full training log per epoch
  - Final test evaluation

Run with:
    python src/phase2_train_single.py --company RELIANCE_minute
    python src/phase2_train_single.py --company ABB --epochs 50
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.card_model import CARD, CARDConfig, SignalDecayLoss
from src.phase1_dataset import get_dataloaders


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING CONFIG
# ─────────────────────────────────────────────────────────────────────────────

class TrainConfig:
    # Model hyperparameters (tuned for 15-min financial windows)
    SEQ_LEN    = 15
    PRED_LEN   = 15
    ENC_IN     = 5          # OHLCV
    D_MODEL    = 32
    D_FF       = 64
    N_HEADS    = 4
    E_LAYERS   = 2
    PATCH_LEN  = 3
    STRIDE     = 1
    BLEND_SIZE = 2
    DP_RANK    = 8
    DROPOUT    = 0.1
    ALPHA      = 0.5        # EMA parameter
    MOMENTUM   = 0.1        # BatchNorm momentum

    # Training hyperparameters
    EPOCHS        = 50
    BATCH_SIZE    = 256      # large batch — we have 650k+ windows per company
    LR            = 1e-4
    WEIGHT_DECAY  = 1e-4
    PATIENCE      = 10       # early stopping patience
    MIN_DELTA     = 1e-6     # minimum improvement to reset patience

    # Paths
    ROOT_DIR = Path(__file__).parent.parent
    PROCESSED_DIR = ROOT_DIR / "data" / "processed"
    MODELS_DIR    = ROOT_DIR / "models"
    LOGS_DIR      = ROOT_DIR / "logs"


cfg = TrainConfig()


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        print(f"  Device : CUDA — {gpu_name}")
    else:
        device = torch.device('cpu')
        print(f"  Device : CPU")
    return device


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-6):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_loss  = float('inf')
        self.counter    = 0
        self.best_epoch = 0

    def step(self, val_loss: float, epoch: int) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.counter    = 0
            self.best_epoch = epoch
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


def save_checkpoint(model, optimizer, scheduler, epoch, val_loss, company, is_best=False):
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    state = {
        'epoch'     : epoch,
        'val_loss'  : val_loss,
        'company'   : company,
        'model_state'    : model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
    }
    # Always save latest checkpoint (for resume)
    torch.save(state, cfg.MODELS_DIR / f"{company}_latest.pth")
    # Save best separately
    if is_best:
        torch.save(state, cfg.MODELS_DIR / f"{company}_best.pth")


def load_checkpoint(model, optimizer, scheduler, company, device):
    """Loads latest checkpoint if it exists. Returns start_epoch."""
    ckpt_path = cfg.MODELS_DIR / f"{company}_latest.pth"
    if not ckpt_path.exists():
        return 0, float('inf')

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state['model_state'])
    optimizer.load_state_dict(state['optimizer_state'])
    scheduler.load_state_dict(state['scheduler_state'])
    print(f"  Resumed from epoch {state['epoch']} "
          f"(val_loss={state['val_loss']:.6f})")
    return state['epoch'] + 1, state['val_loss']


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN / EVALUATE FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, loss_fn, device, scaler):
    """One training epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for x, y, mean, std in loader:
        x    = x.to(device)     # (B, C, seq_len)
        y    = y.to(device)     # (B, pred_len)  — already normalized

        optimizer.zero_grad()

        # Mixed precision forward pass
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            pred = model(x)          # (B, pred_len)
            loss = loss_fn(pred, y)

        scaler.scale(loss).backward()
        # Gradient clipping for stability
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    """Evaluate model. Returns avg loss, MAE, MSE on original scale."""
    model.eval()
    total_loss = 0.0
    all_pred   = []
    all_true   = []
    all_mean   = []
    all_std    = []
    n_batches  = 0

    close_idx = 3  # index of 'close' in OHLCV

    for x, y_norm, mean, std in loader:
        x      = x.to(device)
        y_norm = y_norm.to(device)

        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            pred_norm = model(x)
            loss      = loss_fn(pred_norm, y_norm)

        total_loss += loss.item()
        n_batches  += 1

        # Store for metric computation
        all_pred.append(pred_norm.cpu())
        all_true.append(y_norm.cpu())
        all_mean.append(mean[:, close_idx].cpu())   # close channel mean
        all_std.append(std[:, close_idx].cpu())     # close channel std

    avg_loss = total_loss / n_batches

    # Concatenate
    pred_norm = torch.cat(all_pred, dim=0)   # (N, pred_len)
    true_norm = torch.cat(all_true, dim=0)
    means     = torch.cat(all_mean, dim=0).unsqueeze(1)  # (N, 1)
    stds      = torch.cat(all_std,  dim=0).unsqueeze(1)

    # De-normalize → original price scale
    pred_real = pred_norm * stds + means
    true_real = true_norm * stds + means

    mse = ((pred_real - true_real) ** 2).mean().item()
    mae = (pred_real - true_real).abs().mean().item()

    return avg_loss, mse, mae


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def train_company(company: str, epochs: int, resume: bool = True) -> dict:
    """
    Full training pipeline for one company.
    Returns a results dict with final metrics.
    """
    print(f"\n{'='*60}")
    print(f"  Training: {company}")
    print(f"{'='*60}")

    device = get_device()

    # ── Data ──────────────────────────────────────────────────────────────
    print(f"\n  Loading data...")
    try:
        train_loader, val_loader, test_loader, meta = get_dataloaders(
            company,
            batch_size=cfg.BATCH_SIZE,
            num_workers=0,        # 0 is safest on Windows
            apply_revin=True
        )
    except Exception as e:
        return {'company': company, 'status': f'DATA_ERROR: {e}'}

    print(f"  Train batches : {len(train_loader):,}")
    print(f"  Val batches   : {len(val_loader):,}")
    print(f"  Test batches  : {len(test_loader):,}")

    # ── Model ─────────────────────────────────────────────────────────────
    model_cfg = CARDConfig(
        seq_len    = cfg.SEQ_LEN,
        pred_len   = cfg.PRED_LEN,
        enc_in     = cfg.ENC_IN,
        d_model    = cfg.D_MODEL,
        d_ff       = cfg.D_FF,
        n_heads    = cfg.N_HEADS,
        e_layers   = cfg.E_LAYERS,
        patch_len  = cfg.PATCH_LEN,
        stride     = cfg.STRIDE,
        blend_size = cfg.BLEND_SIZE,
        dp_rank    = cfg.DP_RANK,
        dropout    = cfg.DROPOUT,
        alpha      = cfg.ALPHA,
        momentum   = cfg.MOMENTUM,
    )
    model   = CARD(model_cfg).to(device)
    loss_fn = SignalDecayLoss(cfg.PRED_LEN).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Model params  : {n_params:,}")

    # ── Optimizer & Scheduler ─────────────────────────────────────────────
    optimizer = Adam(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=cfg.LR * 0.01)
    scaler    = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    # ── Resume from checkpoint ────────────────────────────────────────────
    start_epoch = 0
    best_val_loss = float('inf')

    if resume:
        start_epoch, best_val_loss = load_checkpoint(
            model, optimizer, scheduler, company, device
        )
        if start_epoch >= epochs:
            print(f"  Already trained for {start_epoch} epochs. Loading best model.")
            best_path = cfg.MODELS_DIR / f"{company}_best.pth"
            if best_path.exists():
                state = torch.load(best_path, map_location=device)
                model.load_state_dict(state['model_state'])
            _, test_mse, test_mae = evaluate(model, test_loader, loss_fn, device)
            return {
                'company'   : company,
                'status'    : 'ALREADY_DONE',
                'test_mse'  : round(test_mse, 6),
                'test_mae'  : round(test_mae, 6),
                'epochs_run': start_epoch,
            }

    # ── Training loop ─────────────────────────────────────────────────────
    early_stop  = EarlyStopping(patience=cfg.PATIENCE, min_delta=cfg.MIN_DELTA)
    history     = []
    cfg.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n  Training for up to {epochs} epochs (early stop patience={cfg.PATIENCE})")
    print(f"  {'Epoch':>6}  {'Train Loss':>11}  {'Val Loss':>10}  "
          f"{'Val MSE':>10}  {'Val MAE':>9}  {'LR':>8}  {'Time':>6}")
    print(f"  {'─'*70}")

    t_start = time.time()

    for epoch in range(start_epoch, epochs):
        t_epoch = time.time()

        train_loss              = train_one_epoch(model, train_loader, optimizer, loss_fn, device, scaler)
        val_loss, val_mse, val_mae = evaluate(model, val_loader, loss_fn, device)
        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - t_epoch

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        save_checkpoint(model, optimizer, scheduler, epoch, val_loss, company, is_best)

        # Log
        history.append({
            'epoch'     : epoch,
            'train_loss': round(train_loss, 6),
            'val_loss'  : round(val_loss,   6),
            'val_mse'   : round(val_mse,    6),
            'val_mae'   : round(val_mae,    6),
            'lr'        : round(current_lr, 8),
        })

        marker = ' ◀ best' if is_best else ''
        print(f"  {epoch+1:>6}  {train_loss:>11.6f}  {val_loss:>10.6f}  "
              f"{val_mse:>10.4f}  {val_mae:>9.4f}  {current_lr:>8.2e}  "
              f"{epoch_time:>5.1f}s{marker}")

        # Save history incrementally
        with open(cfg.LOGS_DIR / f"{company}_history.json", 'w') as f:
            json.dump(history, f, indent=2)

        # Early stopping
        if early_stop.step(val_loss, epoch):
            print(f"\n  Early stopping at epoch {epoch+1} "
                  f"(best was epoch {early_stop.best_epoch+1})")
            break

    total_time = time.time() - t_start

    # ── Final test evaluation (using best checkpoint) ─────────────────────
    print(f"\n  Loading best checkpoint for test evaluation...")
    best_path = cfg.MODELS_DIR / f"{company}_best.pth"
    if best_path.exists():
        state = torch.load(best_path, map_location=device)
        model.load_state_dict(state['model_state'])

    _, test_mse, test_mae = evaluate(model, test_loader, loss_fn, device)

    print(f"\n  ── Final Results ──────────────────────────────────")
    print(f"  Test MSE        : {test_mse:.4f}")
    print(f"  Test MAE        : {test_mae:.4f}")
    print(f"  Best val loss   : {best_val_loss:.6f} (epoch {early_stop.best_epoch+1})")
    print(f"  Total time      : {total_time/60:.1f} min")

    result = {
        'company'       : company,
        'status'        : 'OK',
        'test_mse'      : round(test_mse, 6),
        'test_mae'      : round(test_mae, 6),
        'best_val_loss' : round(best_val_loss, 6),
        'best_epoch'    : early_stop.best_epoch + 1,
        'epochs_run'    : len(history),
        'total_time_min': round(total_time / 60, 2),
    }

    # Save result summary
    with open(cfg.LOGS_DIR / f"{company}_result.json", 'w') as f:
        json.dump(result, f, indent=2)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train CARD model for one company')
    parser.add_argument('--company', type=str, required=True,
                        help='Company name (e.g. RELIANCE_minute)')
    parser.add_argument('--epochs',  type=int, default=cfg.EPOCHS,
                        help=f'Max training epochs (default: {cfg.EPOCHS})')
    parser.add_argument('--no-resume', action='store_true',
                        help='Start training from scratch (ignore existing checkpoint)')
    args = parser.parse_args()

    result = train_company(
        company = args.company,
        epochs  = args.epochs,
        resume  = not args.no_resume
    )

    print(f"\n  Result: {result}")