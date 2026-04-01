"""
CARD MODEL — Adapted for Financial Time Series (Phase 2)
=========================================================
Original paper: "CARD: Channel Aligned Robust Blend Transformer
                 for Time Series Forecasting" (ICLR 2024)

Adaptations for this project:
  - seq_len=15, pred_len=15  (short horizon, 1-min financial data)
  - enc_in=5                 (OHLCV channels)
  - Smaller d_model (32)     (avoid overfitting on short windows)
  - Signal decay loss        (from the paper, Section 4)
  - RevIN applied externally in Dataset class

Architecture components:
  1. Tokenization          — patch the 15-step input into tokens
  2. CARD Attention Block  — dual attention: over tokens + over channels
     a. Token attention    — temporal correlations (with EMA smoothing)
     b. Channel attention  — cross-channel deps (with dynamic projection)
     c. Hidden-dim attn    — local info within each patch
  3. Token Blend Module    — multi-scale knowledge via head merging
  4. MLP Decoder           — project flattened tokens → pred_len output
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG DATACLASS
# ─────────────────────────────────────────────────────────────────────────────

class CARDConfig:
    def __init__(
        self,
        seq_len    : int   = 15,      # input sequence length (minutes)
        pred_len   : int   = 15,      # prediction horizon (minutes)
        enc_in     : int   = 5,       # number of input channels (OHLCV)
        d_model    : int   = 32,      # hidden dimension
        d_ff       : int   = 64,      # feedforward dimension
        n_heads    : int   = 4,       # number of attention heads
        e_layers   : int   = 2,       # number of encoder layers
        patch_len  : int   = 3,       # patch length for tokenization
        stride     : int   = 1,       # stride for tokenization
        blend_size : int   = 2,       # token blend size (multi-scale)
        dp_rank    : int   = 8,       # dynamic projection rank
        dropout    : float = 0.1,     # dropout rate
        alpha      : float = 0.5,     # EMA smoothing parameter
        momentum   : float = 0.1,     # batch norm momentum
    ):
        self.seq_len   = seq_len
        self.pred_len  = pred_len
        self.enc_in    = enc_in
        self.d_model   = d_model
        self.d_ff      = d_ff
        self.n_heads   = n_heads
        self.e_layers  = e_layers
        self.patch_len = patch_len
        self.stride    = stride
        self.blend_size = blend_size
        self.dp_rank   = dp_rank
        self.dropout   = dropout
        self.alpha     = alpha
        self.momentum  = momentum

        # Derived
        self.patch_num          = int((seq_len - patch_len) / stride + 1)
        self.total_token_number = self.patch_num + 1   # +1 for CLS token
        self.head_dim           = d_model // n_heads

        assert d_model % n_heads == 0, \
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        assert n_heads % blend_size == 0, \
            f"n_heads ({n_heads}) must be divisible by blend_size ({blend_size})"


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY: Transpose layer (for BatchNorm on sequence dimension)
# ─────────────────────────────────────────────────────────────────────────────

class Transpose(nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super().__init__()
        self.dim1, self.dim2 = dim1, dim2

    def forward(self, x):
        return x.transpose(self.dim1, self.dim2)


# ─────────────────────────────────────────────────────────────────────────────
# CARD ATTENTION BLOCK
# ─────────────────────────────────────────────────────────────────────────────

class CARDAttention(nn.Module):
    """
    Single CARD attention block. Can operate in two modes:
      over_channel=False → attention over token dimension (temporal)
      over_channel=True  → attention over channel dimension (cross-variable)

    Key components:
      - EMA smoothing on Q, K  (improves robustness per paper Section 3.2)
      - Attention over hidden dims  (captures local patch info)
      - Dynamic projection for K, V when over_channel  (reduces complexity)
      - Token blend module  (multi-scale via head merging)
    """

    def __init__(self, cfg: CARDConfig, over_channel: bool = False):
        super().__init__()
        self.cfg          = cfg
        self.over_channel = over_channel
        self.n_heads      = cfg.n_heads
        self.head_dim     = cfg.head_dim
        self.blend_size   = cfg.blend_size

        # QKV projection
        self.qkv          = nn.Linear(cfg.d_model, cfg.d_model * 3, bias=True)
        self.attn_dropout = nn.Dropout(cfg.dropout)

        # Post-attention norms
        self.norm_post1 = nn.Sequential(
            Transpose(1, 2), nn.BatchNorm1d(cfg.d_model, momentum=cfg.momentum), Transpose(1, 2)
        )
        self.norm_post2 = nn.Sequential(
            Transpose(1, 2), nn.BatchNorm1d(cfg.d_model, momentum=cfg.momentum), Transpose(1, 2)
        )
        self.norm_attn = nn.Sequential(
            Transpose(1, 2), nn.BatchNorm1d(cfg.d_model, momentum=cfg.momentum), Transpose(1, 2)
        )

        # Feed-forward networks (one for each attention branch)
        self.ff1 = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, cfg.d_model)
        )
        self.ff2 = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, cfg.d_model)
        )

        # Dynamic projection (used when over_channel=True)
        self.dp_k = nn.Linear(cfg.head_dim, cfg.dp_rank)
        self.dp_v = nn.Linear(cfg.head_dim, cfg.dp_rank)

        # EMA matrix — precomputed, not learnable (paper Section 3.2)
        max_size = max(cfg.enc_in, cfg.total_token_number, cfg.dp_rank)
        ema_mat  = torch.zeros(max_size, max_size)
        alpha    = cfg.alpha
        ema_mat[0, 0] = 1.0
        for i in range(1, cfg.total_token_number):
            for j in range(i):
                ema_mat[i, j] = ema_mat[i-1, j] * (1 - alpha)
            ema_mat[i, i] = alpha
        self.register_buffer('ema_matrix', ema_mat)

    def ema(self, src: torch.Tensor) -> torch.Tensor:
        """Apply EMA smoothing along the sequence dimension."""
        T = src.shape[-2]
        return torch.einsum('bnhad,ga->bnhgd', src, self.ema_matrix[:T, :T])

    def dynamic_projection(self, src: torch.Tensor, mlp: nn.Linear) -> torch.Tensor:
        """Reduce channel dimension to dp_rank via learned soft pooling."""
        proj = F.softmax(mlp(src), dim=-1)             # (..., C, dp_rank)
        return torch.einsum('bnhef,bnhec->bnhcf', src, proj)  # (..., dp_rank, head_dim)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """
        Args:
            src: (B, nvars, T, d_model)
                 nvars = enc_in  when over_channel=False (processing each channel)
                 nvars = total_token_number when over_channel=True (processing each token)
        Returns:
            (B, nvars, T, d_model)
        """
        B, nvars, T, d = src.shape

        # Project to Q, K, V and split into heads
        qkv = self.qkv(src)                                       # (B, nvars, T, 3*d)
        qkv = qkv.reshape(B, nvars, T, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(3, 0, 1, 4, 2, 5)                      # (3, B, nvars, H, T, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # ── Token attention (with EMA) ─────────────────────────────────────
        if not self.over_channel:
            q_ema = self.ema(q)
            k_ema = self.ema(k)
            score = torch.einsum('bnhed,bnhfd->bnhef', q_ema, k_ema) / math.sqrt(self.head_dim)
            attn  = self.attn_dropout(F.softmax(score, dim=-1))
            out_token = torch.einsum('bnhef,bnhfd->bnhed', attn, v)
        else:
            # Dynamic projection on K and V to reduce channel complexity
            k_dp = self.dynamic_projection(k, self.dp_k)
            v_dp = self.dynamic_projection(v, self.dp_v)
            q_ema  = self.ema(q)
            k_ema  = self.ema(k_dp)
            score  = torch.einsum('bnhed,bnhfd->bnhef', q_ema, k_ema) / math.sqrt(self.head_dim)
            attn   = self.attn_dropout(F.softmax(score, dim=-1))
            out_token = torch.einsum('bnhef,bnhfd->bnhed', attn, v_dp)

        # ── Attention over hidden dimensions ────────────────────────────────
        score_h  = torch.einsum('bnhae,bnhaf->bnhef', q, k) / math.sqrt(T)
        attn_h   = self.attn_dropout(F.softmax(score_h, dim=-1))
        out_hidden = torch.einsum('bnhef,bnhaf->bnhae', attn_h, v)

        # ── Token blend module ──────────────────────────────────────────────
        # Merges adjacent tokens within the same head → multi-scale tokens
        # Pure torch replacement for einops:
        # 'bn (hl1 hl2 hl3) d -> bn hl2 (hl3 hl1) d'
        def blend(out):
            # out: (B, nvars, H, T, head_dim)
            BN = B * nvars
            h1 = self.n_heads // self.blend_size   # heads per group
            h2 = T                                  # token length
            h3 = self.blend_size                    # blend size
            out_flat = out.reshape(BN, self.n_heads * T, self.head_dim)
            # Decompose sequence dim: (BN, h1, h2, h3, head_dim)
            out_r = out_flat.reshape(BN, h1, h2, h3, self.head_dim)
            # Permute to (BN, h2, h3, h1, head_dim)
            out_p = out_r.permute(0, 2, 3, 1, 4).contiguous()
            # Merge h3 and h1 → (BN, h2, h3*h1, head_dim)
            out_b = out_p.reshape(BN, h2, h3 * h1, self.head_dim)
            # Flatten last two dims → (BN, h2, n_heads*head_dim)
            return out_b.reshape(BN, h2, self.n_heads * self.head_dim)

        out1 = blend(out_token)    # (B*nvars, T, d_model)
        out2 = blend(out_hidden)   # (B*nvars, T, d_model)

        # Post-norm
        out1 = self.norm_post1(out1).reshape(B, nvars, T, d)
        out2 = self.norm_post2(out2).reshape(B, nvars, T, d)

        # Add both branches + residual + norm
        src2 = self.ff1(out1) + self.ff2(out2)
        src  = src + src2
        src  = self.norm_attn(
            src.reshape(B * nvars, T, d)
        ).reshape(B, nvars, T, d)

        return src


# ─────────────────────────────────────────────────────────────────────────────
# CARD MODEL
# ─────────────────────────────────────────────────────────────────────────────

class CARD(nn.Module):
    """
    Full CARD model for financial time series forecasting.

    Input  : x  of shape (B, C, seq_len)   — C=5 OHLCV channels
    Output : out of shape (B, pred_len)     — predicted close prices (normalized)

    The model:
      1. Tokenizes input into patches
      2. Adds CLS token + positional embedding
      3. Runs e_layers of dual attention (token + channel alternating)
      4. Flattens and projects to pred_len
    """

    def __init__(self, cfg: CARDConfig):
        super().__init__()
        self.cfg = cfg

        # ── Tokenization ──────────────────────────────────────────────────
        self.input_projection = nn.Linear(cfg.patch_len, cfg.d_model)
        self.pos_embedding    = nn.Parameter(
            torch.randn(cfg.patch_num, cfg.d_model) * 1e-2
        )
        self.cls_token  = nn.Parameter(torch.randn(1, cfg.d_model) * 1e-2)
        self.input_drop = nn.Dropout(cfg.dropout)

        # ── Dual attention encoder ─────────────────────────────────────────
        # e_layers of: channel-attention → token-attention (as in paper Fig 1)
        self.attn_over_channel = nn.ModuleList([
            CARDAttention(cfg, over_channel=True)  for _ in range(cfg.e_layers)
        ])
        self.attn_over_token   = nn.ModuleList([
            CARDAttention(cfg, over_channel=False) for _ in range(cfg.e_layers)
        ])
        self.layer_mlp  = nn.ModuleList([
            nn.Linear(cfg.d_model, cfg.d_model) for _ in range(cfg.e_layers)
        ])
        self.layer_drop = nn.ModuleList([
            nn.Dropout(cfg.dropout) for _ in range(cfg.e_layers)
        ])
        self.layer_norm = nn.ModuleList([
            nn.Sequential(
                Transpose(1, 2),
                nn.BatchNorm1d(cfg.d_model, momentum=cfg.momentum),
                Transpose(1, 2)
            ) for _ in range(cfg.e_layers)
        ])

        # ── MLP decoder ───────────────────────────────────────────────────
        # Input: flattened (total_token_number * d_model) per channel
        # We use only the close channel (index 3) for output,
        # but the encoder sees all 5 channels
        decoder_in = cfg.total_token_number * cfg.d_model
        self.decoder = nn.Linear(decoder_in, cfg.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, seq_len)  — normalized OHLCV input

        Returns:
            out: (B, pred_len)  — predicted close prices (normalized)
        """
        B, C, L = x.shape
        cfg = self.cfg

        # ── 1. Tokenization ───────────────────────────────────────────────
        # Unfold into patches: (B, C, patch_num, patch_len)
        x_patch = x.unfold(dimension=-1, size=cfg.patch_len, step=cfg.stride)
        # Project each patch: (B, C, patch_num, d_model)
        x_embed = self.input_drop(self.input_projection(x_patch)) + self.pos_embedding

        # Add CLS token: (B, C, total_token_number, d_model)
        cls = self.cls_token.unsqueeze(0).unsqueeze(0).expand(B, C, -1, -1)
        x_embed = torch.cat([cls, x_embed], dim=2)

        # ── 2. Dual attention encoder ─────────────────────────────────────
        # x_embed: (B, C, total_token_number, d_model)
        h = x_embed
        T = cfg.total_token_number

        for attn_c, attn_t, mlp, drop, norm in zip(
            self.attn_over_channel,
            self.attn_over_token,
            self.layer_mlp,
            self.layer_drop,
            self.layer_norm
        ):
            # Channel attention: permute so nvars=T, process across C
            # Input to channel attn: (B, T, C, d_model)
            h_c = attn_c(h.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)

            # Token attention: nvars=C, process across T
            # Input to token attn: (B, C, T, d_model)
            h_t = attn_t(h_c)

            # Residual + norm
            h = drop(mlp(h_c + h_t)) + h
            h = norm(h.reshape(B * C, T, -1)).reshape(B, C, T, -1)

        # ── 3. MLP decoder ────────────────────────────────────────────────
        # Use CLOSE channel (index 3) for final prediction
        close_tokens = h[:, 3, :, :]                  # (B, T, d_model)
        flat         = close_tokens.reshape(B, -1)    # (B, T*d_model)
        out          = self.decoder(flat)              # (B, pred_len)

        return out


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL DECAY LOSS (Paper Section 4, Equation 12)
# ─────────────────────────────────────────────────────────────────────────────

class SignalDecayLoss(nn.Module):
    """
    Robust loss function from CARD paper (Section 4).
    Weights each prediction step by l^{-1/2} where l is the step index.

    Rationale: far-future predictions have higher variance → weight them less.
    Near-future predictions contribute more to generalization.

    Loss = (1/L) * sum_{l=1}^{L} l^{-0.5} * |pred_l - true_l|
    """

    def __init__(self, pred_len: int):
        super().__init__()
        # Precompute weights: [1^-0.5, 2^-0.5, ..., L^-0.5]
        steps   = torch.arange(1, pred_len + 1, dtype=torch.float32)
        weights = steps.pow(-0.5)
        weights = weights / weights.sum()   # normalize so they sum to 1
        self.register_buffer('weights', weights)

    def forward(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, pred_len)
            true: (B, pred_len)
        Returns:
            scalar loss
        """
        abs_err = torch.abs(pred - true)                 # (B, pred_len)
        weighted = abs_err * self.weights.unsqueeze(0)   # (B, pred_len)
        return weighted.mean()


# ─────────────────────────────────────────────────────────────────────────────
# QUICK SANITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing CARD model...")

    cfg   = CARDConfig()
    model = CARD(cfg)
    loss_fn = SignalDecayLoss(cfg.pred_len)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters : {n_params:,}")
    print(f"  Config           : seq={cfg.seq_len}, pred={cfg.pred_len}, "
          f"C={cfg.enc_in}, d={cfg.d_model}, heads={cfg.n_heads}, "
          f"layers={cfg.e_layers}, patch={cfg.patch_len}")

    # Forward pass
    B = 8
    x   = torch.randn(B, cfg.enc_in, cfg.seq_len)
    out = model(x)
    print(f"\n  Input shape  : {x.shape}")
    print(f"  Output shape : {out.shape}  (expected: ({B}, {cfg.pred_len}))")

    # Loss
    target = torch.randn(B, cfg.pred_len)
    loss   = loss_fn(out, target)
    print(f"  Loss value   : {loss.item():.6f}")

    # Backward pass
    loss.backward()
    print(f"\n  ✓ Forward + backward pass successful!")

    # Check gradient flow
    grad_norms = {n: p.grad.norm().item()
                  for n, p in model.named_parameters()
                  if p.grad is not None}
    print(f"  ✓ Gradients flowing in {len(grad_norms)} parameter tensors")
    print(f"\n  CARD model is ready for training.")