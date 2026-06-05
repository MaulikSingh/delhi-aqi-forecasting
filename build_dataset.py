"""
build_dataset.py
Creates sliding window sequences from feature_array.npy
Window: 30 days input → 7 days output (AQI only)
Splits: 70% train / 15% val / 15% test (chronological)
Normalizes features using MinMax scaler fit on train only.

Outputs:
  processed/X_train.npy  (N_train, 30, 10, 7)
  processed/y_train.npy  (N_train, 7, 10)
  processed/X_val.npy
  processed/y_val.npy
  processed/X_test.npy
  processed/y_test.npy
  processed/scaler_params.json
  processed/dataset_info.json
"""

import numpy as np
import json
import os

# ── CONFIG ─────────────────────────────────────────────────────────────────
PROCESSED_DIR = "processed"
WINDOW        = 30   # input days
HORIZON       = 7    # forecast days
AQI_IDX       = 6    # AQI is feature index 6

TRAIN_RATIO   = 0.70
VAL_RATIO     = 0.15
# test = remaining 0.15

np.random.seed(42)

# ── LOAD ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Building Sliding Window Dataset")
    print(f"  Window: {WINDOW} days → Horizon: {HORIZON} days")
    print("=" * 60)

    feature_array = np.load(os.path.join(PROCESSED_DIR, "feature_array.npy"))
    n_days, n_stations, n_features = feature_array.shape
    print(f"  Feature array: {feature_array.shape}")

    with open(os.path.join(PROCESSED_DIR, "station_order.json")) as f:
        station_order = json.load(f)
    print(f"  Stations ({n_stations}): {station_order}")

    # ── SLIDING WINDOWS ────────────────────────────────────────────────────
    X_list, y_list = [], []

    for t in range(n_days - WINDOW - HORIZON + 1):
        x = feature_array[t : t + WINDOW]           # (30, 10, 7)
        y = feature_array[t + WINDOW : t + WINDOW + HORIZON, :, AQI_IDX]  # (7, 10)

        # Skip windows with any NaN in input or output
        if np.isnan(x).any() or np.isnan(y).any():
            continue

        X_list.append(x)
        y_list.append(y)

    X = np.array(X_list, dtype=np.float32)  # (N, 30, 10, 7)
    y = np.array(y_list, dtype=np.float32)  # (N, 7, 10)
    N = len(X)
    print(f"\n  Total valid sequences: {N}")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")

    # ── CHRONOLOGICAL SPLIT ────────────────────────────────────────────────
    n_train = int(N * TRAIN_RATIO)
    n_val   = int(N * VAL_RATIO)
    n_test  = N - n_train - n_val

    X_train = X[:n_train]
    y_train = y[:n_train]
    X_val   = X[n_train : n_train + n_val]
    y_val   = y[n_train : n_train + n_val]
    X_test  = X[n_train + n_val:]
    y_test  = y[n_train + n_val:]

    print(f"\n  Train : {n_train} sequences")
    print(f"  Val   : {n_val}   sequences")
    print(f"  Test  : {n_test}  sequences")

    # ── NORMALIZE ──────────────────────────────────────────────────────────
    # MinMax per feature, fit on train only
    # X shape: (N, 30, 10, 7) — normalize across dim 0,1,2 per feature
    print("\n  Fitting MinMax scaler on train set...")

    feat_min = np.zeros(n_features, dtype=np.float32)
    feat_max = np.zeros(n_features, dtype=np.float32)

    X_train_flat = X_train.reshape(-1, n_features)  # (N*30*10, 7)
    for f in range(n_features):
        feat_min[f] = X_train_flat[:, f].min()
        feat_max[f] = X_train_flat[:, f].max()

    def normalize(arr):
        arr = arr.copy()
        for f in range(n_features):
            denom = feat_max[f] - feat_min[f]
            if denom > 0:
                arr[..., f] = (arr[..., f] - feat_min[f]) / denom
            else:
                arr[..., f] = 0.0
        return arr

    X_train = normalize(X_train)
    X_val   = normalize(X_val)
    X_test  = normalize(X_test)

    # Normalize y (AQI) using AQI scaler
    aqi_min = float(feat_min[AQI_IDX])
    aqi_max = float(feat_max[AQI_IDX])
    aqi_denom = aqi_max - aqi_min

    def normalize_y(arr):
        if aqi_denom > 0:
            return (arr - aqi_min) / aqi_denom
        return arr

    y_train = normalize_y(y_train)
    y_val   = normalize_y(y_val)
    y_test  = normalize_y(y_test)

    print(f"  AQI range (train): [{aqi_min:.1f}, {aqi_max:.1f}]")

    # ── SAVE ───────────────────────────────────────────────────────────────
    np.save(os.path.join(PROCESSED_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "X_val.npy"),   X_val)
    np.save(os.path.join(PROCESSED_DIR, "y_val.npy"),   y_val)
    np.save(os.path.join(PROCESSED_DIR, "X_test.npy"),  X_test)
    np.save(os.path.join(PROCESSED_DIR, "y_test.npy"),  y_test)

    # Scaler params (needed for inverse transform at evaluation)
    scaler = {
        "feat_min": feat_min.tolist(),
        "feat_max": feat_max.tolist(),
        "aqi_min":  aqi_min,
        "aqi_max":  aqi_max,
        "features": ["pm25","pm10","no2","so2","o3","co","aqi"],
        "aqi_idx":  AQI_IDX,
    }
    with open(os.path.join(PROCESSED_DIR, "scaler_params.json"), "w") as f:
        json.dump(scaler, f, indent=2)

    # Dataset info (model reads this to get N, F)
    info = {
        "n_stations":  n_stations,
        "n_features":  n_features,
        "window":      WINDOW,
        "horizon":     HORIZON,
        "n_train":     n_train,
        "n_val":       n_val,
        "n_test":      n_test,
        "station_order": station_order,
        "aqi_idx":     AQI_IDX,
    }
    with open(os.path.join(PROCESSED_DIR, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print("\n  Saved all splits:")
    print(f"    X_train: {X_train.shape}  y_train: {y_train.shape}")
    print(f"    X_val  : {X_val.shape}    y_val  : {y_val.shape}")
    print(f"    X_test : {X_test.shape}   y_test : {y_test.shape}")
    print(f"    scaler_params.json")
    print(f"    dataset_info.json")

    print("\n" + "=" * 60)
    print("  Dataset build complete.")
    print(f"  Input shape per sample  : (30, 10, 7)")
    print(f"  Output shape per sample : (7, 10)")
    print("=" * 60)


if __name__ == "__main__":
    main()