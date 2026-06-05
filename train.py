"""
train.py
Training script for ST-GAT-Transformer-BiLSTM
Saves best model checkpoint based on val loss.
"""

import torch
import torch.nn as nn
import numpy as np
import json
import os
import time
from model import STGATTransformerBiLSTM

torch.manual_seed(42)
np.random.seed(42)

# ── CONFIG ──────────────────────────────────────────────────────────────────
PROCESSED_DIR  = "processed"
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Training hyperparameters (exact from original)
BATCH_SIZE     = 16
LR             = 1e-3
MAX_EPOCHS     = 150
PATIENCE       = 20        # early stopping
GRAD_CLIP      = 1.0
WEIGHT_DECAY   = 1e-4
LR_STEP        = 10        # reduce LR every N epochs without improvement
LR_GAMMA       = 0.5
MIN_LR         = 1e-5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── DATA LOADER ─────────────────────────────────────────────────────────────

def make_loader(X, y, batch_size, shuffle=False):
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    ds  = torch.utils.data.TensorDataset(X_t, y_t)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=0, pin_memory=True,
    )


# ── METRICS ─────────────────────────────────────────────────────────────────

def inverse_scale_aqi(arr, aqi_min, aqi_max):
    return arr * (aqi_max - aqi_min) + aqi_min


def compute_metrics(pred, true, aqi_min, aqi_max):
    """pred, true: numpy arrays in normalised scale."""
    p = inverse_scale_aqi(pred, aqi_min, aqi_max)
    t = inverse_scale_aqi(true, aqi_min, aqi_max)
    mae  = np.mean(np.abs(p - t))
    rmse = np.sqrt(np.mean((p - t) ** 2))
    # MAPE — avoid div by zero
    mask = t > 1.0
    mape = np.mean(np.abs((p[mask] - t[mask]) / t[mask])) * 100 if mask.any() else 0.0
    return mae, rmse, mape


# ── TRAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  ST-GAT-Transformer-BiLSTM — Training")
    print("=" * 60)

    # Load dataset info
    info   = json.load(open(os.path.join(PROCESSED_DIR, "dataset_info.json")))
    scaler = json.load(open(os.path.join(PROCESSED_DIR, "scaler_params.json")))
    N      = info["n_stations"]
    F      = info["n_features"]
    W      = info["window"]
    H      = info["horizon"]
    aqi_min= scaler["aqi_min"]
    aqi_max= scaler["aqi_max"]

    print(f"  Device     : {DEVICE}")
    print(f"  Stations   : {N}  Features: {F}  Window: {W}  Horizon: {H}")
    print(f"  AQI range  : [{aqi_min:.1f}, {aqi_max:.1f}]")

    # Load data
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    X_val   = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    y_val   = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))

    print(f"  Train: {len(X_train)}  Val: {len(X_val)}")

    train_loader = make_loader(X_train, y_train, BATCH_SIZE, shuffle=True)
    val_loader   = make_loader(X_val,   y_val,   BATCH_SIZE, shuffle=False)

    # Load static adjacency
    A0 = torch.tensor(
        np.load(os.path.join(PROCESSED_DIR, "A0_static.npy")),
        dtype=torch.float32
    ).to(DEVICE)

    # Model
    model = STGATTransformerBiLSTM(N, F, W, H).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters : {total_params:,}")

    # Optimizer + scheduler + loss
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_GAMMA,
        patience=LR_STEP, min_lr=MIN_LR,
    )
    criterion = nn.MSELoss()

    # Training loop
    best_val_loss  = float("inf")
    best_epoch     = 0
    patience_count = 0
    history        = []

    print(f"\n  {'Epoch':>5} {'Train Loss':>12} {'Val Loss':>10} "
          f"{'Val MAE':>8} {'Val RMSE':>9} {'Val MAPE':>9} {'LR':>8} {'Time':>6}")
    print(f"  {'-'*75}")

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()

        # ── TRAIN ──
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb, A0)          # (B, H, N)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            train_losses.append(loss.item())

        train_loss = np.mean(train_losses)

        # ── VALIDATE ──
        model.eval()
        val_losses, all_pred, all_true = [], [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb, A0)
                pred_t = pred                        # (B, H, N)
                true_t = yb        # (B, H, N)
                loss   = criterion(pred_t, true_t)
                val_losses.append(loss.item())
                all_pred.append(pred_t.cpu().numpy())
                all_true.append(true_t.cpu().numpy())

        val_loss = np.mean(val_losses)
        all_pred = np.concatenate(all_pred, axis=0)
        all_true = np.concatenate(all_true, axis=0)
        mae, rmse, mape = compute_metrics(all_pred, all_true, aqi_min, aqi_max)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed    = time.time() - t0

        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_loss, "val_mae": mae,
            "val_rmse": rmse, "val_mape": mape,
        })

        print(f"  {epoch:>5} {train_loss:>12.6f} {val_loss:>10.6f} "
              f"{mae:>8.2f} {rmse:>9.2f} {mape:>8.2f}% "
              f"{current_lr:>8.6f} {elapsed:>5.1f}s")

        # Save best
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            best_epoch     = epoch
            patience_count = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "val_loss":    val_loss,
                "val_mae":     mae,
                "val_rmse":    rmse,
                "val_mape":    mape,
            }, os.path.join(CHECKPOINT_DIR, "best_model.pth"))
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"\n  Early stopping at epoch {epoch} "
                      f"(best epoch {best_epoch}, val_loss={best_val_loss:.6f})")
                break

    # Save history
    json.dump(history, open(os.path.join(CHECKPOINT_DIR, "history.json"), "w"), indent=2)

    print(f"\n{'='*60}")
    print(f"  Training complete.")
    print(f"  Best epoch     : {best_epoch}")
    print(f"  Best val loss  : {best_val_loss:.6f}")

    # Load best and report final val metrics
    ckpt = torch.load(os.path.join(CHECKPOINT_DIR, "best_model.pth"), map_location=DEVICE)
    print(f"  Best val MAE   : {ckpt['val_mae']:.2f}")
    print(f"  Best val RMSE  : {ckpt['val_rmse']:.2f}")
    print(f"  Best val MAPE  : {ckpt['val_mape']:.2f}%")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()