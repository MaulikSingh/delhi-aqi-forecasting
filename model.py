"""
model.py
ST-GAT-Transformer-BiLSTM Architecture
Sanity check: python model.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as Fn
import numpy as np
import json, os

torch.manual_seed(42)
np.random.seed(42)

# ── CONFIG ──────────────────────────────────────────────────────────────────
PROCESSED_DIR = "processed"

# Model hyperparameters (exact from original)
D_MODEL     = 128
GAT_HEADS   = 4
GAT_DROPOUT = 0.1
TF_HEADS    = 8
TF_LAYERS   = 3
TF_DROPOUT  = 0.1
BILSTM_HIDDEN = 64
BILSTM_LAYERS = 2
BILSTM_DROPOUT= 0.1

# ── HYBRID ADJACENCY ────────────────────────────────────────────────────────

class HybridAdjacency(nn.Module):
    """
    A = alpha * A0 + (1-alpha) * sigmoid(Al)
    A0: static geographic matrix (fixed)
    Al: learnable matrix (initialized randomly)
    alpha: learnable scalar in [0,1]
    """
    def __init__(self, n_stations):
        super().__init__()
        self.Al    = nn.Parameter(torch.randn(n_stations, n_stations) * 0.01)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, A0):
        alpha = torch.sigmoid(self.alpha)
        Al    = torch.sigmoid(self.Al)
        A     = alpha * A0 + (1.0 - alpha) * Al
        return A


# ── GAT LAYER ───────────────────────────────────────────────────────────────

class GATLayer(nn.Module):
    """
    Single-head GAT layer.
    h'_i = sigma( sum_{j in N(i)} alpha_ij * W * h_j )
    """
    def __init__(self, in_dim, out_dim, dropout=GAT_DROPOUT):
        super().__init__()
        self.W   = nn.Linear(in_dim, out_dim, bias=False)
        self.a   = nn.Linear(2 * out_dim, 1, bias=False)
        self.drop= nn.Dropout(dropout)
        self.out_dim = out_dim

    def forward(self, h, A):
        # h: (B, N, in_dim)
        # A: (N, N) adjacency
        B, N, _ = h.shape
        Wh = self.W(h)                            # (B, N, out_dim)

        # Compute attention scores
        Wh_i = Wh.unsqueeze(2).expand(-1,-1,N,-1) # (B,N,N,out_dim)
        Wh_j = Wh.unsqueeze(1).expand(-1,N,-1,-1) # (B,N,N,out_dim)
        e = self.a(torch.cat([Wh_i, Wh_j], dim=-1)).squeeze(-1)  # (B,N,N)
        e = Fn.leaky_relu(e, 0.2)

        # Mask with adjacency (zero edges → -inf before softmax)
        mask = (A == 0).unsqueeze(0).expand(B, -1, -1)
        e    = e.masked_fill(mask, float("-inf"))
        attn = Fn.softmax(e, dim=-1)             # (B,N,N)
        attn = self.drop(attn)

        # Aggregate
        out  = torch.bmm(attn, Wh)               # (B,N,out_dim)
        return Fn.elu(out), attn


class MultiHeadGAT(nn.Module):
    """K-head GAT — concatenate outputs."""
    def __init__(self, in_dim, out_dim, n_heads=GAT_HEADS, dropout=GAT_DROPOUT):
        super().__init__()
        assert out_dim % n_heads == 0
        self.head_dim = out_dim // n_heads
        self.heads    = nn.ModuleList([
            GATLayer(in_dim, self.head_dim, dropout) for _ in range(n_heads)
        ])
        self.n_heads  = n_heads

    def forward(self, h, A):
        outs, attns = [], []
        for head in self.heads:
            o, a = head(h, A)
            outs.append(o)
            attns.append(a)
        # Concatenate heads
        out = torch.cat(outs, dim=-1)   # (B, N, out_dim)
        return out, attns


# ── TRANSFORMER ENCODER ──────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200, dropout=TF_DROPOUT):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos= torch.arange(0, max_len).unsqueeze(1).float()
        div= torch.exp(torch.arange(0, d_model, 2).float()
                       * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.drop(x)


class TransformerEncoder(nn.Module):
    def __init__(self, d_model=D_MODEL, n_heads=TF_HEADS,
                 n_layers=TF_LAYERS, dropout=TF_DROPOUT):
        super().__init__()
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, x):
        # x: (B, W, d_model)
        x = self.pos_enc(x)
        return self.encoder(x)   # (B, W, d_model)


# ── BILSTM DECODER ───────────────────────────────────────────────────────────

class BiLSTMDecoder(nn.Module):
    def __init__(self, in_dim, hidden=BILSTM_HIDDEN,
                 n_layers=BILSTM_LAYERS, dropout=BILSTM_DROPOUT, horizon=7):
        super().__init__()
        self.lstm    = nn.LSTM(
            in_dim, hidden, n_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.out_proj = nn.Linear(hidden * 2, horizon)

    def forward(self, x):
        # x: (B, W, in_dim)
        lstm_out, _ = self.lstm(x)         # (B, W, hidden*2)
        # Use last timestep for prediction
        last = lstm_out[:, -1, :]          # (B, hidden*2)
        return self.out_proj(last)         # (B, horizon)


# ── FULL MODEL ───────────────────────────────────────────────────────────────

class STGATTransformerBiLSTM(nn.Module):
    """
    Full architecture:
    Input (B, W, N, F)
    -> Input projection (B, W, N, D)
    -> For each timestep: MultiHeadGAT spatial aggregation
    -> Per station: TransformerEncoder temporal modelling
    -> Per station: BiLSTMDecoder -> H predictions
    -> Output (B, H, N)
    """
    def __init__(self, n_stations, n_features, window=30, horizon=7,
                 d_model=D_MODEL):
        super().__init__()
        self.n_stations = n_stations
        self.n_features = n_features
        self.window     = window
        self.horizon    = horizon
        self.d_model    = d_model

        # Components
        self.hybrid_adj = HybridAdjacency(n_stations)
        self.input_proj = nn.Linear(n_features, d_model)
        self.gat        = MultiHeadGAT(d_model, d_model, n_heads=GAT_HEADS)
        self.tf_encoder = TransformerEncoder(d_model)
        self.decoder    = BiLSTMDecoder(d_model, horizon=horizon)

    def forward(self, x, A0):
        """
        x  : (B, W, N, F)
        A0 : (N, N) static adjacency on same device
        Returns: (B, H, N)
        """
        B, W, N, F = x.shape

        # Hybrid adjacency (computed once per forward pass)
        A = self.hybrid_adj(A0)  # (N, N)

        # Input projection
        x = self.input_proj(x)   # (B, W, N, D)

        # GAT spatial aggregation at each timestep
        gat_out = torch.zeros_like(x)
        for t in range(W):
            h_t = x[:, t, :, :]             # (B, N, D)
            h_t, _ = self.gat(h_t, A)       # (B, N, D)
            gat_out[:, t, :, :] = h_t

        # Transformer + BiLSTM per station
        preds = []
        for n in range(N):
            s_seq = gat_out[:, :, n, :]     # (B, W, D)
            s_enc = self.tf_encoder(s_seq)  # (B, W, D)
            s_pred= self.decoder(s_enc)     # (B, H)
            preds.append(s_pred)

        out = torch.stack(preds, dim=2)     # (B, H, N)
        return out


# ── SANITY CHECK ─────────────────────────────────────────────────────────────

def sanity_check():
    print("=" * 60)
    print("  Running model sanity check...")
    print("=" * 60)

    info = json.load(open(os.path.join(PROCESSED_DIR, "dataset_info.json")))
    N = info["n_stations"]
    F = info["n_features"]
    W = info["window"]
    H = info["horizon"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device     : {device}")
    print(f"  N stations : {N}")
    print(f"  N features : {F}")
    print(f"  Window     : {W}")
    print(f"  Horizon    : {H}")

    model = STGATTransformerBiLSTM(N, F, W, H).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters : {total_params:,}")

    # Dummy forward pass
    B   = 4
    x   = torch.randn(B, W, N, F).to(device)
    A0  = torch.randn(N, N).to(device)
    out = model(x, A0)

    print(f"  Input shape  : {tuple(x.shape)}")
    print(f"  Output shape : {tuple(out.shape)}")
    assert out.shape == (B, H, N), f"Expected ({B},{H},{N}), got {out.shape}"

    # Gradient check
    loss = out.mean()
    loss.backward()
    print(f"  Gradient check: PASSED")
    print("=" * 60)
    print("  Sanity check complete.")
    print("=" * 60)

    return model


if __name__ == "__main__":
    sanity_check()