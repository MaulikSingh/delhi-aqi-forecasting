"""
ablation.py
Trains 3 ablation variants and compares with full model.
Variants:
  1. BiLSTM_only      - no GAT, no Transformer
  2. Transformer_BiLSTM - no GAT
  3. GAT_BiLSTM       - no Transformer

Each trains for 80 epochs (enough to converge).
Saves results to checkpoints/ablation_results.json
"""

import torch
import torch.nn as nn
import numpy as np
import json
import os
import time

torch.manual_seed(42)
np.random.seed(42)

PROCESSED_DIR  = "processed"
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
LR         = 1e-3
MAX_EPOCHS = 80
PATIENCE   = 15
GRAD_CLIP  = 1.0

# ── ABLATION MODEL VARIANTS ─────────────────────────────────────────────────

import torch.nn.functional as Fn


# --- Shared components (copied from model.py for self-contained script) ---

class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.W  = nn.Linear(in_dim, out_dim, bias=False)
        self.a  = nn.Linear(2*out_dim, 1, bias=False)
        self.drop = nn.Dropout(dropout)
    def forward(self, h, A):
        B, N, _ = h.shape
        Wh = self.W(h)
        Wi = Wh.unsqueeze(2).expand(-1,-1,N,-1)
        Wj = Wh.unsqueeze(1).expand(-1,N,-1,-1)
        e  = self.a(torch.cat([Wi,Wj],dim=-1)).squeeze(-1)
        e  = Fn.leaky_relu(e, 0.2)
        mask = (A==0).unsqueeze(0).expand(B,-1,-1)
        e  = e.masked_fill(mask, float("-inf"))
        attn = Fn.softmax(e, dim=-1)
        attn = self.drop(attn)
        return Fn.elu(torch.bmm(attn, Wh))

class MultiHeadGAT(nn.Module):
    def __init__(self, in_dim, out_dim, n_heads=4, dropout=0.1):
        super().__init__()
        self.head_dim = out_dim // n_heads
        self.heads = nn.ModuleList([
            GATLayer(in_dim, self.head_dim, dropout) for _ in range(n_heads)
        ])
    def forward(self, h, A):
        return torch.cat([head(h,A) for head in self.heads], dim=-1)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200, dropout=0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0)/d_model))
        pe[:,0::2] = torch.sin(pos*div)
        pe[:,1::2] = torch.cos(pos*div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return self.drop(x + self.pe[:,:x.size(1)])

class HybridAdjacency(nn.Module):
    def __init__(self, n_stations):
        super().__init__()
        self.Al    = nn.Parameter(torch.randn(n_stations, n_stations)*0.01)
        self.alpha = nn.Parameter(torch.tensor(0.5))
    def forward(self, A0):
        return torch.sigmoid(self.alpha)*A0 + (1-torch.sigmoid(self.alpha))*torch.sigmoid(self.Al)

# ── VARIANT 1: BiLSTM Only ───────────────────────────────────────────────────

class BiLSTMOnly(nn.Module):
    """No GAT, no Transformer. Raw features -> BiLSTM -> output."""
    def __init__(self, n_stations, n_features, window=30, horizon=7, d_model=128):
        super().__init__()
        self.n_stations = n_stations
        self.horizon    = horizon
        self.input_proj = nn.Linear(n_features, d_model)
        self.lstm = nn.LSTM(d_model, 64, 2, batch_first=True,
                            bidirectional=True, dropout=0.1)
        self.out  = nn.Linear(128, horizon)

    def forward(self, x, A0=None):
        B, W, N, F = x.shape
        preds = []
        for n in range(N):
            s = self.input_proj(x[:,:,n,:])   # (B,W,D)
            o, _ = self.lstm(s)               # (B,W,128)
            preds.append(self.out(o[:,-1,:]))  # (B,H)
        return torch.stack(preds, dim=2)       # (B,H,N)


# ── VARIANT 2: Transformer + BiLSTM (no GAT) ────────────────────────────────

class TransformerBiLSTM(nn.Module):
    """Transformer temporal encoding but no GAT spatial encoding."""
    def __init__(self, n_stations, n_features, window=30, horizon=7, d_model=128):
        super().__init__()
        self.n_stations = n_stations
        self.horizon    = horizon
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc    = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model*4,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.tf_enc = nn.TransformerEncoder(layer, num_layers=3)
        self.lstm   = nn.LSTM(d_model, 64, 2, batch_first=True,
                              bidirectional=True, dropout=0.1)
        self.out    = nn.Linear(128, horizon)

    def forward(self, x, A0=None):
        B, W, N, F = x.shape
        preds = []
        for n in range(N):
            s = self.input_proj(x[:,:,n,:])
            s = self.pos_enc(s)
            s = self.tf_enc(s)
            o, _ = self.lstm(s)
            preds.append(self.out(o[:,-1,:]))
        return torch.stack(preds, dim=2)


# ── VARIANT 3: GAT + BiLSTM (no Transformer) ────────────────────────────────

class GATBiLSTM(nn.Module):
    """GAT spatial encoding but no Transformer — straight to BiLSTM."""
    def __init__(self, n_stations, n_features, window=30, horizon=7, d_model=128):
        super().__init__()
        self.n_stations = n_stations
        self.horizon    = horizon
        self.hybrid_adj = HybridAdjacency(n_stations)
        self.input_proj = nn.Linear(n_features, d_model)
        self.gat        = MultiHeadGAT(d_model, d_model, n_heads=4)
        self.lstm       = nn.LSTM(d_model, 64, 2, batch_first=True,
                                  bidirectional=True, dropout=0.1)
        self.out        = nn.Linear(128, horizon)

    def forward(self, x, A0):
        B, W, N, F = x.shape
        A  = self.hybrid_adj(A0)
        x  = self.input_proj(x)
        gat_out = torch.zeros_like(x)
        for t in range(W):
            gat_out[:,t,:,:] = self.gat(x[:,t,:,:], A)
        preds = []
        for n in range(N):
            s = gat_out[:,:,n,:]
            o, _ = self.lstm(s)
            preds.append(self.out(o[:,-1,:]))
        return torch.stack(preds, dim=2)


# ── TRAINING UTILS ───────────────────────────────────────────────────────────

def make_loader(X, y, batch_size, shuffle=False):
    ds = torch.utils.data.TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    return torch.utils.data.DataLoader(ds, batch_size=batch_size,
                                       shuffle=shuffle, num_workers=0)

def inverse_scale(arr, aqi_min, aqi_max):
    return arr * (aqi_max - aqi_min) + aqi_min

def compute_metrics(pred_norm, true_norm, aqi_min, aqi_max):
    p = inverse_scale(pred_norm, aqi_min, aqi_max)
    t = inverse_scale(true_norm, aqi_min, aqi_max)
    mae  = float(np.mean(np.abs(p-t)))
    rmse = float(np.sqrt(np.mean((p-t)**2)))
    mask = t > 1.0
    mape = float(np.mean(np.abs((p[mask]-t[mask])/t[mask]))*100) if mask.any() else 0.0
    ss_res = np.sum((t-p)**2)
    ss_tot = np.sum((t-np.mean(t))**2)
    r2 = float(1 - ss_res/ss_tot) if ss_tot > 0 else 0.0
    return {"MAE":mae,"RMSE":rmse,"MAPE":mape,"R2":r2}

def train_variant(model, train_loader, val_loader, A0, aqi_min, aqi_max, name):
    print(f"\n  Training: {name}")
    print(f"  {'Epoch':>5} {'Val MAE':>8} {'Val RMSE':>9}")
    print(f"  {'-'*25}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-5
    )
    criterion = nn.MSELoss()

    best_val  = float("inf")
    best_metrics = {}
    patience_count = 0

    for epoch in range(1, MAX_EPOCHS+1):
        # Train
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb, A0)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        # Val
        model.eval()
        all_pred, all_true = [], []
        val_loss_sum = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb, A0)
                val_loss_sum += criterion(pred, yb).item()
                all_pred.append(pred.cpu().numpy())
                all_true.append(yb.cpu().numpy())

        val_loss = val_loss_sum / len(val_loader)
        p = np.concatenate(all_pred)
        t = np.concatenate(all_true)
        m = compute_metrics(p, t, aqi_min, aqi_max)

        scheduler.step(val_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  {epoch:>5} {m['MAE']:>8.2f} {m['RMSE']:>9.2f}")

        if val_loss < best_val:
            best_val = val_loss
            best_metrics = m
            patience_count = 0
            torch.save(model.state_dict(),
                       os.path.join(CHECKPOINT_DIR, f"ablation_{name}.pth"))
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"  Early stop at epoch {epoch}")
                break

    print(f"  Best → MAE:{best_metrics['MAE']:.2f}  "
          f"RMSE:{best_metrics['RMSE']:.2f}  "
          f"R²:{best_metrics['R2']:.4f}")
    return best_metrics


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("="*60)
    print("  Ablation Study")
    print("="*60)

    info   = json.load(open(os.path.join(PROCESSED_DIR,"dataset_info.json")))
    scaler = json.load(open(os.path.join(PROCESSED_DIR,"scaler_params.json")))
    N, F   = info["n_stations"], info["n_features"]
    W, H   = info["window"], info["horizon"]
    aqi_min, aqi_max = scaler["aqi_min"], scaler["aqi_max"]

    X_train = np.load(os.path.join(PROCESSED_DIR,"X_train.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR,"y_train.npy"))
    X_val   = np.load(os.path.join(PROCESSED_DIR,"X_val.npy"))
    y_val   = np.load(os.path.join(PROCESSED_DIR,"y_val.npy"))

    train_loader = make_loader(X_train, y_train, BATCH_SIZE, shuffle=True)
    val_loader   = make_loader(X_val,   y_val,   BATCH_SIZE)

    A0 = torch.tensor(
        np.load(os.path.join(PROCESSED_DIR,"A0_static.npy")),
        dtype=torch.float32
    ).to(DEVICE)

    variants = [
        ("BiLSTM_only",        BiLSTMOnly(N,F,W,H)),
        ("Transformer_BiLSTM", TransformerBiLSTM(N,F,W,H)),
        ("GAT_BiLSTM",         GATBiLSTM(N,F,W,H)),
    ]

    ablation_results = {}
    for name, model in variants:
        model = model.to(DEVICE)
        metrics = train_variant(model, train_loader, val_loader,
                                A0, aqi_min, aqi_max, name)
        ablation_results[name] = {k: float(v) for k, v in metrics.items()}

    # Load full model results
    full_results = json.load(open(os.path.join(CHECKPOINT_DIR,"test_results.json")))
    ablation_results["Full_model"] = full_results["model_metrics"]

    # Save
    with open(os.path.join(CHECKPOINT_DIR,"ablation_results.json"),"w") as f:
        json.dump(ablation_results, f, indent=2)

    # Print comparison table
    print(f"\n{'='*60}")
    print(f"  ABLATION STUDY RESULTS")
    print(f"{'='*60}")
    print(f"  {'Model':<25} {'MAE':>8} {'RMSE':>8} {'MAPE':>8} {'R²':>8}")
    print(f"  {'-'*55}")
    order = ["BiLSTM_only","Transformer_BiLSTM","GAT_BiLSTM","Full_model"]
    for name in order:
        if name in ablation_results:
            m = ablation_results[name]
            print(f"  {name:<25} {m['MAE']:>8.2f} {m['RMSE']:>8.2f} "
                  f"{m.get('MAPE',0):>8.2f} {m.get('R2',0):>8.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()