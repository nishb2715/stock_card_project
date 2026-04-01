import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Tuple, Dict

# FIXED: Points to stock_card_project/data/processed
ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

class StockDataset(Dataset):
    def __init__(self, company: str, split: str, apply_revin: bool = True):
        assert split in ['train', 'val', 'test'], f"split must be 'train', 'val', or 'test', got '{split}'"

        self.company = company
        self.split = split
        self.apply_revin = apply_revin

        # FIXED: Look inside company-specific folder (e.g., data/processed/ABB/)
        company_dir = PROCESSED_DIR / company
        
        if not company_dir.exists():
            raise FileNotFoundError(f"Directory not found: {company_dir}")

        # Load data
        data_path = company_dir / f'{split}.npz'
        if not data_path.exists():
            raise FileNotFoundError(f"File not found: {data_path}")
            
        data = np.load(data_path, allow_pickle=True)
        self.X = data['X'].astype(np.float32) 
        self.y = data['y'].astype(np.float32) 
        self.timestamps = data['timestamps']

        # Load meta
        meta_path = company_dir / 'meta.json'
        with open(meta_path) as f:
            self.meta = json.load(f)

        self.input_len = self.meta['input_len']
        self.pred_len = self.meta['pred_len']
        self.n_channels = self.meta['n_channels']
        self.feature_cols = self.meta['feature_cols']
        self.target_col = self.meta['target_col']
        self.close_idx = self.feature_cols.index(self.target_col)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x_raw = self.X[idx] 
        y_raw = self.y[idx] 

        if self.apply_revin:
            revin_mean = x_raw.mean(axis=0) 
            revin_std = x_raw.std(axis=0) 
            min_std = np.abs(revin_mean) * 0.001 + 1e-8
            revin_std = np.maximum(revin_std, min_std)

            x_norm = (x_raw - revin_mean) / revin_std 
            close_mean = revin_mean[self.close_idx]
            close_std = revin_std[self.close_idx]
            y_norm = (y_raw - close_mean) / close_std 
        else:
            x_norm, y_norm = x_raw, y_raw
            revin_mean, revin_std = np.zeros(self.n_channels), np.ones(self.n_channels)

        # Transpose for CARD: (Channels, Time)
        x_enc = torch.tensor(x_norm.T, dtype=torch.float32) 
        y_t = torch.tensor(y_norm, dtype=torch.float32)
        mean_t = torch.tensor(revin_mean, dtype=torch.float32)
        std_t = torch.tensor(revin_std, dtype=torch.float32)

        return x_enc, y_t, mean_t, std_t

def get_dataloaders(company: str, batch_size: int = 64, num_workers: int = 0, apply_revin: bool = True):
    train_ds = StockDataset(company, 'train', apply_revin=apply_revin)
    val_ds = StockDataset(company, 'val', apply_revin=apply_revin)
    test_ds = StockDataset(company, 'test', apply_revin=apply_revin)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, train_ds.meta