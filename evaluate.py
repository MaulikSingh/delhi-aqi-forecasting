"""
evaluate.py
Loads best_model.pth, runs on test set, computes all metrics,
generates all figures needed for the paper.

Metrics: MAE, RMSE, MAPE, RRMSE, R2
Figures:
  fig_horizon_error.png     - MAE per forecast horizon day
  fig_station_heatmap.png   - MAE per station per horizon
  fig_predictions.png       - Predicted vs actual AQI traces
  fig_scatter.png           - Scatter plot predicted vs actual
  fig_category_accuracy.png - AQI category accuracy bar chart
"""

import torch
import torch.nn as nn
import numpy as np
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import STGATTransformerBiLSTM

torch.manual_seed(42)
np.random.seed(42)

PROCESSED_DIR  = "processed"
CHECKPOINT_DIR = "checkpoints"
FIGURES_DIR    = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CPCB AQI categories
AQI_CATEGORIES = [
    (0,   50,  "Good",       "#00b050"),
    (51,  100, "Satisfactory","#92d050"),
    (101, 200, "Moderate",   "#ffff00"),
    (201, 300, "Poor",       "#ff9900"),
    (301, 400, "Very Poor",  "#ff0000"),
    (401, 500, "Severe",     "#c00000"),
]

def get_category(aqi):
    for lo, hi, name, _ in AQI_CATEGORIES:
        if lo <= aqi <= hi:
            return name
    return "Severe"

def inverse_scale(arr, aqi_min, aqi_max):
    return arr * (aqi_max - aqi_min) + aqi_min

def compute_all_metrics(pred, true):
    """All metrics on raw AQI scale arrays."""
    mae  = float(np.mean(np.abs(pred - true)))
    rmse = float(np.sqrt(np.mean((pred - true)**2)))
    # MAPE
    mask = true > 1.0
    mape = float(np.mean(np.abs((pred[mask]-true[mask])/true[mask]))*100) if mask.any() else 0.0
    # RRMSE
    rrmse = float(rmse / np.mean(true) * 100)
    # R2
    ss_res = np.sum((true - pred)**2)
    ss_tot = np.sum((true - np.mean(true))**2)
    r2 = float(1 - ss_res/ss_tot) if ss_tot > 0 else 0.0
    # sMAPE
    smape = float(np.mean(2*np.abs(pred-true)/(np.abs(pred)+np.abs(true)+1e-8))*100)
    return {"MAE":mae,"RMSE":rmse,"MAPE":mape,"RRMSE":rrmse,"R2":r2,"sMAPE":smape}

def main():
    print("="*60)
    print("  ST-GAT-Transformer-BiLSTM — Evaluation")
    print("="*60)

    # Load info
    info   = json.load(open(os.path.join(PROCESSED_DIR,"dataset_info.json")))
    scaler = json.load(open(os.path.join(PROCESSED_DIR,"scaler_params.json")))
    N      = info["n_stations"]
    F      = info["n_features"]
    W      = info["window"]
    H      = info["horizon"]
    aqi_min= scaler["aqi_min"]
    aqi_max= scaler["aqi_max"]
    stations = info["station_order"]

    # Load test data
    X_test = np.load(os.path.join(PROCESSED_DIR,"X_test.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR,"y_test.npy"))

    # Load adjacency
    A0 = torch.tensor(
        np.load(os.path.join(PROCESSED_DIR,"A0_static.npy")),
        dtype=torch.float32
    ).to(DEVICE)

    # Load model
    model = STGATTransformerBiLSTM(N, F, W, H).to(DEVICE)
    ckpt  = torch.load(
        os.path.join(CHECKPOINT_DIR,"best_model.pth"),
        map_location=DEVICE, weights_only=False
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  Loaded checkpoint from epoch {ckpt['epoch']}")

    # Run inference
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.float32),
        ),
        batch_size=32, shuffle=False
    )

    all_pred, all_true = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            pred = model(xb, A0)           # (B, H, N)
            all_pred.append(pred.cpu().numpy())
            all_true.append(yb.numpy())    # (B, H, N)

    pred_norm = np.concatenate(all_pred, axis=0)  # (Ntest, H, N)
    true_norm = np.concatenate(all_true, axis=0)

    # Inverse scale
    pred = inverse_scale(pred_norm, aqi_min, aqi_max)
    true = inverse_scale(true_norm, aqi_min, aqi_max)
    pred = np.clip(pred, 0, 500)

    print(f"\n  Test set shape: {pred.shape}  (samples, horizon, stations)")

    # ── OVERALL METRICS ────────────────────────────────────────────────────
    metrics = compute_all_metrics(pred, true)
    print(f"\n  {'='*40}")
    print(f"  OVERALL TEST SET METRICS")
    print(f"  {'='*40}")
    for k, v in metrics.items():
        print(f"  {k:<8}: {v:.4f}")

    # ── PERSISTENCE BASELINE ───────────────────────────────────────────────
    # Last AQI value in input window repeated for H days
    X_raw = np.load(os.path.join(PROCESSED_DIR,"X_test.npy"))
    # AQI is last feature (idx 6 in normalised)
    last_aqi_norm = X_raw[:, -1, :, 6]   # (Ntest, N)
    last_aqi = inverse_scale(last_aqi_norm, aqi_min, aqi_max)
    persist_pred = np.stack([last_aqi]*H, axis=1)  # (Ntest, H, N)
    persist_metrics = compute_all_metrics(persist_pred, true)
    print(f"\n  PERSISTENCE BASELINE")
    print(f"  {'='*40}")
    for k, v in persist_metrics.items():
        print(f"  {k:<8}: {v:.4f}")

    rmse_improvement = (persist_metrics["RMSE"] - metrics["RMSE"]) / persist_metrics["RMSE"] * 100
    print(f"\n  RMSE improvement over persistence: {rmse_improvement:.1f}%")

    # ── HORIZON ANALYSIS ───────────────────────────────────────────────────
    print(f"\n  HORIZON ANALYSIS (MAE per day)")
    print(f"  {'Day':<6} {'Model MAE':>10} {'Persist MAE':>12}")
    print(f"  {'-'*30}")
    horizon_mae_model   = []
    horizon_mae_persist = []
    for h in range(H):
        m = float(np.mean(np.abs(pred[:,h,:] - true[:,h,:])))
        p = float(np.mean(np.abs(persist_pred[:,h,:] - true[:,h,:])))
        horizon_mae_model.append(m)
        horizon_mae_persist.append(p)
        print(f"  Day {h+1:<3} {m:>10.2f} {p:>12.2f}")

    # ── STATION ANALYSIS ───────────────────────────────────────────────────
    print(f"\n  PER-STATION MAE")
    print(f"  {'Station':<20} {'MAE':>8} {'RMSE':>8}")
    print(f"  {'-'*38}")
    station_mae  = []
    station_rmse = []
    for n, sname in enumerate(stations):
        m = float(np.mean(np.abs(pred[:,:,n] - true[:,:,n])))
        r = float(np.sqrt(np.mean((pred[:,:,n]-true[:,:,n])**2)))
        station_mae.append(m)
        station_rmse.append(r)
        print(f"  {sname:<20} {m:>8.2f} {r:>8.2f}")

    # ── CATEGORY ACCURACY ──────────────────────────────────────────────────
    pred_flat = pred.flatten()
    true_flat = true.flatten()
    correct = sum(
        get_category(p) == get_category(t)
        for p, t in zip(pred_flat, true_flat)
    )
    cat_acc = 100 * correct / len(pred_flat)

    # Within-one-band
    def cat_idx(aqi):
        for i, (lo, hi, _, _) in enumerate(AQI_CATEGORIES):
            if lo <= aqi <= hi:
                return i
        return 5
    within_one = sum(
        abs(cat_idx(p) - cat_idx(t)) <= 1
        for p, t in zip(pred_flat, true_flat)
    )
    within_one_pct = 100 * within_one / len(pred_flat)
    print(f"\n  Category accuracy (exact band) : {cat_acc:.1f}%")
    print(f"  Within-one-band accuracy       : {within_one_pct:.1f}%")

    # ── SAVE RESULTS ───────────────────────────────────────────────────────
    results = {
        "model_metrics":      {k: float(v) for k, v in metrics.items()},
        "persistence_metrics":{k: float(v) for k, v in persist_metrics.items()},
        "rmse_improvement_pct": float(rmse_improvement),
        "category_accuracy":  float(cat_acc),
        "within_one_band":    float(within_one_pct),
        "horizon_mae_model":  [float(x) for x in horizon_mae_model],
        "horizon_mae_persist":[float(x) for x in horizon_mae_persist],
        "station_mae":        {s: float(m) for s,m in zip(stations, station_mae)},
        "station_rmse":       {s: float(r) for s,r in zip(stations, station_rmse)},
        "best_epoch":         int(ckpt["epoch"]),
    }
    with open(os.path.join(CHECKPOINT_DIR,"test_results.json"),"w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved test_results.json")

    # ── FIGURES ────────────────────────────────────────────────────────────

    # Fig 1 — Horizon error
    fig, ax = plt.subplots(figsize=(7, 4))
    days = list(range(1, H+1))
    ax.plot(days, horizon_mae_model,   "b-o", label="ST-GAT-Transformer-BiLSTM", linewidth=2)
    ax.plot(days, horizon_mae_persist, "r--s", label="Persistence baseline", linewidth=2)
    ax.set_xlabel("Forecast Horizon (days)")
    ax.set_ylabel("MAE (AQI units)")
    ax.set_title("MAE vs Forecast Horizon")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(days)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR,"fig_horizon_error.png"), dpi=150)
    plt.close()

    # Fig 2 — Station heatmap
    station_horizon_mae = np.zeros((N, H))
    for n in range(N):
        for h in range(H):
            station_horizon_mae[n, h] = np.mean(np.abs(pred[:,h,n]-true[:,h,n]))
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(station_horizon_mae, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(H))
    ax.set_xticklabels([f"Day {i+1}" for i in range(H)])
    ax.set_yticks(range(N))
    ax.set_yticklabels([s.replace("_"," ") for s in stations])
    plt.colorbar(im, ax=ax, label="MAE (AQI units)")
    ax.set_title("MAE per Station per Forecast Horizon")
    for n in range(N):
        for h in range(H):
            ax.text(h, n, f"{station_horizon_mae[n,h]:.0f}",
                    ha="center", va="center", fontsize=7,
                    color="white" if station_horizon_mae[n,h]>40 else "black")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR,"fig_station_heatmap.png"), dpi=150)
    plt.close()

    # Fig 3 — Predictions vs actual (first station, first 60 test days)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    sample_stations = [0, 4, 9]  # anand_vihar, indirapuram, wazirpur
    for ax, s_idx in zip(axes, sample_stations):
        # Day-1 predictions across test samples
        p_line = pred[:60, 0, s_idx]
        t_line = true[:60, 0, s_idx]
        ax.plot(t_line, "k-",  label="Actual",    linewidth=1.5)
        ax.plot(p_line, "b--", label="Predicted", linewidth=1.5, alpha=0.85)
        ax.set_ylabel("AQI")
        ax.set_title(f"{stations[s_idx].replace('_',' ').title()} — Day-1 Forecast")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        # Add AQI band shading
        ax.axhspan(0,   50,  alpha=0.05, color="green")
        ax.axhspan(50,  100, alpha=0.05, color="yellow")
        ax.axhspan(100, 200, alpha=0.05, color="orange")
        ax.axhspan(200, 300, alpha=0.05, color="red")
        ax.axhspan(300, 500, alpha=0.05, color="darkred")
    axes[-1].set_xlabel("Test sample index")
    plt.suptitle("Predicted vs Actual AQI — Day-1 Forecasts", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR,"fig_predictions.png"), dpi=150)
    plt.close()

    # Fig 4 — Scatter plot
    fig, ax = plt.subplots(figsize=(6, 6))
    # Sample 2000 points to avoid overplotting
    idx = np.random.choice(len(pred_flat), min(2000, len(pred_flat)), replace=False)
    ax.scatter(true_flat[idx], pred_flat[idx], alpha=0.3, s=8, color="steelblue")
    lims = [0, 500]
    ax.plot(lims, lims, "r-", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual AQI")
    ax.set_ylabel("Predicted AQI")
    ax.set_title(f"Predicted vs Actual AQI\nR²={metrics['R2']:.3f}  RMSE={metrics['RMSE']:.1f}")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR,"fig_scatter.png"), dpi=150)
    plt.close()

    # Fig 5 — Category accuracy bar chart
    cat_names  = [c[2] for c in AQI_CATEGORIES]
    cat_colors = [c[3] for c in AQI_CATEGORIES]
    cat_correct= []
    cat_total  = []
    for lo, hi, name, _ in AQI_CATEGORIES:
        mask = (true_flat >= lo) & (true_flat <= hi)
        total= mask.sum()
        if total > 0:
            corr = sum(get_category(p)==name for p,t in zip(pred_flat[mask],true_flat[mask]))
            cat_correct.append(100*corr/total)
        else:
            cat_correct.append(0.0)
        cat_total.append(int(total))
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(cat_names, cat_correct, color=cat_colors, edgecolor="black", alpha=0.85)
    ax.set_ylabel("Category Accuracy (%)")
    ax.set_title(f"AQI Category Accuracy by Severity Band\n"
                 f"Overall exact: {cat_acc:.1f}%  Within-one-band: {within_one_pct:.1f}%")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis="y")
    for bar, acc, total in zip(bars, cat_correct, cat_total):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                f"{acc:.0f}%\n(n={total})", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR,"fig_category_accuracy.png"), dpi=150)
    plt.close()

    print(f"\n  Saved all figures to {FIGURES_DIR}/")
    print(f"\n{'='*60}")
    print(f"  FINAL SUMMARY FOR PAPER")
    print(f"{'='*60}")
    print(f"  Test MAE   : {metrics['MAE']:.2f}")
    print(f"  Test RMSE  : {metrics['RMSE']:.2f}")
    print(f"  Test MAPE  : {metrics['MAPE']:.2f}%")
    print(f"  Test RRMSE : {metrics['RRMSE']:.2f}%")
    print(f"  Test R²    : {metrics['R2']:.4f}")
    print(f"  Test sMAPE : {metrics['sMAPE']:.2f}%")
    print(f"  Persistence RMSE: {persist_metrics['RMSE']:.2f}")
    print(f"  RMSE improvement: {rmse_improvement:.1f}%")
    print(f"  Category accuracy (exact)    : {cat_acc:.1f}%")
    print(f"  Category accuracy (within-1) : {within_one_pct:.1f}%")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()