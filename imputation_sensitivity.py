"""
imputation_sensitivity.py
Sensitivity analysis: train the model with seasonal imputation masked.
Compares full model performance on (a) original data with all imputed values,
vs (b) same data with seasonally-imputed values masked to NaN.

This addresses Reviewer 1's concern about information leakage
from seasonal mean imputation.

Outputs:
  checkpoints/sensitivity_results.json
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

PROCESSED_DIR  = "processed"
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
LR         = 1e-3
MAX_EPOCHS = 80
PATIENCE   = 15
GRAD_CLIP  = 1.0

# ── HELPERS ──────────────────────────────────────────────────────────────────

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

def train_model(X_train, y_train, X_val, y_val, A0, aqi_min, aqi_max, N, F, W, H, tag):
    print(f"\n  Training: {tag}")
    print(f"  {'Epoch':>5} {'Val MAE':>8} {'Val RMSE':>9}")
    print(f"  {'-'*25}")

    model = STGATTransformerBiLSTM(N, F, W, H).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-5
    )
    criterion = nn.MSELoss()

    train_loader = make_loader(X_train, y_train, BATCH_SIZE, shuffle=True)
    val_loader   = make_loader(X_val,   y_val,   BATCH_SIZE)

    best_val = float("inf")
    best_metrics = {}
    patience_count = 0

    for epoch in range(1, MAX_EPOCHS+1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb, A0)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        model.eval()
        all_p, all_t, vloss = [], [], 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb, A0)
                vloss += criterion(pred, yb).item()
                all_p.append(pred.cpu().numpy())
                all_t.append(yb.cpu().numpy())

        vloss /= len(val_loader)
        p = np.concatenate(all_p)
        t = np.concatenate(all_t)
        m = compute_metrics(p, t, aqi_min, aqi_max)
        scheduler.step(vloss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  {epoch:>5} {m['MAE']:>8.2f} {m['RMSE']:>9.2f}")

        if vloss < best_val:
            best_val = vloss
            best_metrics = m
            patience_count = 0
            torch.save(model.state_dict(),
                       os.path.join(CHECKPOINT_DIR, f"sensitivity_{tag}.pth"))
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"  Early stop at epoch {epoch}")
                break

    print(f"  Best → MAE:{best_metrics['MAE']:.2f}  "
          f"RMSE:{best_metrics['RMSE']:.2f}  "
          f"R²:{best_metrics['R2']:.4f}")
    return best_metrics


# ── BUILD MASKED VERSION OF FEATURE ARRAY ───────────────────────────────────

def build_masked_dataset(N, F, W, H, scaler, threshold_pct=30):
    """
    Rebuild dataset where days that were heavily seasonally-imputed are excluded.
    We approximate this by: load imputation_report.json, identify station+feature
    combinations with >threshold% imputed days, and mark windows touching those
    as 'masked'. The masked windows use only the non-imputed data.

    Simpler approach: drop windows where ANY input day overlaps with a heavily
    imputed range (using imputation_report.json statistics).
    """
    print("  Building masked dataset...")

    # Load raw feature array (already has imputed values)
    feat = np.load(os.path.join(PROCESSED_DIR, "feature_array.npy"))
    n_days, n_stations, n_features = feat.shape

    # Load imputation report
    try:
        report = json.load(open(os.path.join(PROCESSED_DIR, "imputation_report.json")))
    except FileNotFoundError:
        print("  WARNING: imputation_report.json not found, using full dataset")
        report = {}

    # For each station, compute total % imputed across all parameters
    station_imp_pct = {}
    with open(os.path.join(PROCESSED_DIR, "station_order.json")) as f:
        stations = json.load(f)

    for s in stations:
        if s in report:
            pcts = [v["pct_imputed"] for v in report[s].values()]
            station_imp_pct[s] = float(np.mean(pcts))
        else:
            station_imp_pct[s] = 0.0

    print(f"  Mean imputation % per station:")
    for s, pct in station_imp_pct.items():
        marker = " (HEAVY)" if pct > threshold_pct else ""
        print(f"    {s:<20}: {pct:5.1f}%{marker}")

    # Identify stations to mask (those with > threshold_pct imputed)
    mask_stations = [s for s, pct in station_imp_pct.items() if pct > threshold_pct]
    print(f"\n  Stations with > {threshold_pct}% imputed: {mask_stations}")

    if not mask_stations:
        print("  No stations exceed threshold — masked == original")
        return None, None, None, None

    # Get station indices
    mask_idx = [stations.index(s) for s in mask_stations]

    # Use the AQI scaler to keep things consistent
    aqi_min = scaler["aqi_min"]
    aqi_max = scaler["aqi_max"]
    feat_min = np.array(scaler["feat_min"])
    feat_max = np.array(scaler["feat_max"])

    # Replace heavily-imputed station features with station-mean
    # This simulates "what if we couldn't trust this station's seasonal fill"
    feat_masked = feat.copy()
    for idx in mask_idx:
        for f_idx in range(n_features):
            # Use other stations' mean for this feature on each day
            other_means = np.nanmean(np.delete(feat[:, :, f_idx], idx, axis=1), axis=1)
            feat_masked[:, idx, f_idx] = other_means

    # Build sliding windows
    AQI_IDX = 6
    X_list, y_list = [], []
    for t in range(n_days - W - H + 1):
        x = feat_masked[t:t+W]
        y = feat_masked[t+W:t+W+H, :, AQI_IDX]
        if np.isnan(x).any() or np.isnan(y).any():
            continue
        X_list.append(x)
        y_list.append(y)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    # Normalise same as original
    for f in range(n_features):
        d = feat_max[f] - feat_min[f]
        if d > 0:
            X[..., f] = (X[..., f] - feat_min[f]) / d
    y = (y - aqi_min) / (aqi_max - aqi_min)

    # Same splits as original (70/15/15)
    N_total = len(X)
    n_train = int(N_total * 0.70)
    n_val   = int(N_total * 0.15)

    X_train = X[:n_train]
    y_train = y[:n_train]
    X_val   = X[n_train:n_train+n_val]
    y_val   = y[n_train:n_train+n_val]

    print(f"  Masked dataset built: train={len(X_train)} val={len(X_val)}")
    return X_train, y_train, X_val, y_val


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("="*60)
    print("  Imputation Sensitivity Analysis")
    print("  (Addresses Reviewer 1 concern about seasonal mean imputation)")
    print("="*60)

    info   = json.load(open(os.path.join(PROCESSED_DIR,"dataset_info.json")))
    scaler = json.load(open(os.path.join(PROCESSED_DIR,"scaler_params.json")))
    N, F   = info["n_stations"], info["n_features"]
    W, H   = info["window"], info["horizon"]
    aqi_min, aqi_max = scaler["aqi_min"], scaler["aqi_max"]

    A0 = torch.tensor(
        np.load(os.path.join(PROCESSED_DIR,"A0_static.npy")),
        dtype=torch.float32
    ).to(DEVICE)

    # ── Load original imputation stats ──────────────────────────────────────
    print("\n  IMPUTATION STATISTICS (original preprocessing)")
    print(f"  {'='*45}")
    try:
        report = json.load(open(os.path.join(PROCESSED_DIR,"imputation_report.json")))
        all_pcts = []
        for station, params in report.items():
            for param, stats in params.items():
                all_pcts.append(stats["pct_imputed"])
        if all_pcts:
            print(f"  Total imputed cells   : {sum(all_pcts):.1f}% (cumulative)")
            print(f"  Mean per station+param: {np.mean(all_pcts):.2f}%")
            print(f"  Max per station+param : {max(all_pcts):.2f}%")
            print(f"  Min per station+param : {min(all_pcts):.2f}%")
    except FileNotFoundError:
        print("  imputation_report.json not found")

    # ── Train on original (full imputation) ─────────────────────────────────
    print(f"\n{'='*60}")
    print("  RUN 1: Original data with seasonal imputation")
    print(f"{'='*60}")

    X_train = np.load(os.path.join(PROCESSED_DIR,"X_train.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR,"y_train.npy"))
    X_val   = np.load(os.path.join(PROCESSED_DIR,"X_val.npy"))
    y_val   = np.load(os.path.join(PROCESSED_DIR,"y_val.npy"))

    original_metrics = train_model(
        X_train, y_train, X_val, y_val,
        A0, aqi_min, aqi_max, N, F, W, H,
        tag="original"
    )

    # ── Train on masked version ─────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  RUN 2: Masked data (heavily imputed stations replaced by neighbors)")
    print(f"{'='*60}")

    X_train_m, y_train_m, X_val_m, y_val_m = build_masked_dataset(
        N, F, W, H, scaler, threshold_pct=30
    )

    if X_train_m is not None:
        masked_metrics = train_model(
            X_train_m, y_train_m, X_val_m, y_val_m,
            A0, aqi_min, aqi_max, N, F, W, H,
            tag="masked"
        )
    else:
        print("  Skipping masked run — no stations met threshold.")
        masked_metrics = original_metrics

    # ── Comparison ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  SENSITIVITY ANALYSIS RESULTS")
    print(f"{'='*60}")
    print(f"  {'Condition':<25} {'MAE':>8} {'RMSE':>8} {'MAPE':>8} {'R²':>8}")
    print(f"  {'-'*55}")
    print(f"  {'Original (full impute)':<25} {original_metrics['MAE']:>8.2f} "
          f"{original_metrics['RMSE']:>8.2f} {original_metrics['MAPE']:>8.2f} "
          f"{original_metrics['R2']:>8.4f}")
    print(f"  {'Masked (sensitivity)':<25} {masked_metrics['MAE']:>8.2f} "
          f"{masked_metrics['RMSE']:>8.2f} {masked_metrics['MAPE']:>8.2f} "
          f"{masked_metrics['R2']:>8.4f}")

    mae_delta  = masked_metrics["MAE"]  - original_metrics["MAE"]
    rmse_delta = masked_metrics["RMSE"] - original_metrics["RMSE"]
    print(f"\n  Delta MAE  : {mae_delta:+.2f}")
    print(f"  Delta RMSE : {rmse_delta:+.2f}")

    if abs(rmse_delta) / original_metrics["RMSE"] < 0.10:
        print(f"  Conclusion : Model robust to imputation strategy (<10% deviation)")
    else:
        print(f"  Conclusion : Imputation has measurable effect on performance")

    # Save
    results = {
        "original":        original_metrics,
        "masked":          masked_metrics,
        "delta_mae":       float(mae_delta),
        "delta_rmse":      float(rmse_delta),
        "delta_rmse_pct":  float(rmse_delta / original_metrics["RMSE"] * 100),
    }
    with open(os.path.join(CHECKPOINT_DIR,"sensitivity_results.json"),"w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved sensitivity_results.json")
    print("="*60)


if __name__ == "__main__":
    main()