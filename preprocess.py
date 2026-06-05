"""
preprocess.py
Delhi AQI Data Preprocessing Pipeline
Steps:
1. Load all station CSVs
2. Remove physically impossible readings
3. Resample to daily averages (min 4 hourly readings)
4. Forward/backward fill short gaps (<=3 days)
5. Seasonal mean imputation for longer gaps
6. Compute AQI using India CPCB sub-index formula
7. Save features_matrix.csv and station_order.json

Output shape: (N_days, N_stations, 7_features)
Features: pm25, pm10, no2, so2, o3, co, aqi
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime

# ── CONFIG ─────────────────────────────────────────────────────────────────
RAW_DIR    = "raw_station_data"
OUTPUT_DIR = "processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Stations to use (11 stations)
STATIONS = [
    "anand_vihar",
    "bawana",
    "chandni_chowk",
    "dwarka_sector8",
    "indirapuram",
    "lodhi_road",
    "loni",
    "rohini",
    "sector1_noida",
    "vasundhra",
    "wazirpur",
]

FEATURES = ["pm25", "pm10", "no2", "so2", "o3", "co"]

# Physically impossible value bounds (anything outside = sensor error)
BOUNDS = {
    "pm25": (0, 1000),
    "pm10": (0, 1000),
    "no2":  (0, 500),
    "so2":  (0, 500),
    "o3":   (0, 500),
    "co":   (0, 50),
}

# Min hourly readings per day to compute a valid daily average
MIN_HOURLY = 4

# Short gap fill limit (days)
SHORT_GAP = 3

# Seasonal imputation window (days either side)
SEASONAL_WINDOW = 7

# Date range to align all stations
DATE_START = "2019-01-01"
DATE_END   = "2025-02-28"

# ── CPCB AQI FORMULA ───────────────────────────────────────────────────────
# India CPCB sub-index breakpoints
# Each pollutant: list of (C_low, C_high, I_low, I_high)
AQI_BREAKPOINTS = {
    "pm25": [
        (0,    30,   0,   50),
        (30,   60,  51,  100),
        (60,   90, 101,  200),
        (90,  120, 201,  300),
        (120, 250, 301,  400),
        (250, 500, 401,  500),
    ],
    "pm10": [
        (0,    50,   0,   50),
        (50,  100,  51,  100),
        (100, 250, 101,  200),
        (250, 350, 201,  300),
        (350, 430, 301,  400),
        (430, 600, 401,  500),
    ],
    "no2": [
        (0,    40,   0,   50),
        (40,   80,  51,  100),
        (80,  180, 101,  200),
        (180, 280, 201,  300),
        (280, 400, 301,  400),
        (400, 800, 401,  500),
    ],
    "so2": [
        (0,    40,   0,   50),
        (40,   80,  51,  100),
        (80,  380, 101,  200),
        (380, 800, 201,  300),
        (800,1600, 301,  400),
        (1600,2100,401,  500),
    ],
    "o3": [
        (0,    50,   0,   50),
        (50,  100,  51,  100),
        (100, 168, 101,  200),
        (168, 208, 201,  300),
        (208, 748, 301,  400),
        (748,1000, 401,  500),
    ],
    "co": [
        (0,    1.0,   0,   50),
        (1.0,  2.0,  51,  100),
        (2.0, 10.0, 101,  200),
        (10.0,17.0, 201,  300),
        (17.0,34.0, 301,  400),
        (34.0,50.0, 401,  500),
    ],
}


def compute_sub_index(value, pollutant):
    """Compute CPCB sub-index for a single pollutant value."""
    if pd.isna(value):
        return np.nan
    bps = AQI_BREAKPOINTS[pollutant]
    for (c_lo, c_hi, i_lo, i_hi) in bps:
        if c_lo <= value <= c_hi:
            # Linear interpolation
            return i_lo + (i_hi - i_lo) * (value - c_lo) / (c_hi - c_lo)
    # Beyond highest breakpoint
    return 500.0


def compute_aqi(row):
    """AQI = max of all available sub-indices (CPCB method)."""
    sub_indices = []
    for pol in ["pm25", "pm10", "no2", "so2", "o3"]:
        # CO is in mg/m3 in OpenAQ, convert to mg/m3 (already is)
        val = row.get(pol, np.nan)
        si = compute_sub_index(val, pol)
        if not pd.isna(si):
            sub_indices.append(si)
    if not sub_indices:
        return np.nan
    return min(max(sub_indices), 500.0)


# ── SEASONAL IMPUTATION ────────────────────────────────────────────────────

def seasonal_mean_impute(series, window=SEASONAL_WINDOW):
    """
    Fill NaN values using the mean of the same calendar day ±window days
    across all other years. Preserves real missingness information.
    Reports what fraction was imputed.
    """
    filled = series.copy()
    nan_mask = series.isna()
    n_missing = nan_mask.sum()
    n_imputed = 0

    for idx in series.index[nan_mask]:
        month = idx.month
        day   = idx.day
        # Collect same calendar window across all years
        same_period = []
        for yr in series.index.year.unique():
            if yr == idx.year:
                continue
            try:
                center = pd.Timestamp(year=yr, month=month, day=day)
            except ValueError:
                continue  # e.g. Feb 29 in non-leap year
            for delta in range(-window, window + 1):
                candidate = center + pd.Timedelta(days=delta)
                if candidate in series.index and not pd.isna(series[candidate]):
                    same_period.append(series[candidate])

        if same_period:
            filled[idx] = np.mean(same_period)
            n_imputed += 1

    return filled, n_missing, n_imputed


# ── MAIN PIPELINE ──────────────────────────────────────────────────────────

def load_and_clean_station(station_name):
    """Load CSV, clean, resample to daily."""
    path = os.path.join(RAW_DIR, f"{station_name}.csv")
    if not os.path.exists(path):
        print(f"  ✗ {station_name}.csv not found, skipping")
        return None

    df = pd.read_csv(path, index_col=0, parse_dates=True)

    # Ensure UTC-aware index
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
    df.index.name = "datetime"

    # Keep only feature columns that exist
    cols = [c for c in FEATURES if c in df.columns]
    df = df[cols].copy()

    # Step 1: Remove physically impossible values
    for col in cols:
        if col in BOUNDS:
            lo, hi = BOUNDS[col]
            bad = (df[col] < lo) | (df[col] > hi)
            df.loc[bad, col] = np.nan

    # Step 2: Resample to daily — only if >= MIN_HOURLY valid readings
    daily = df.resample("1D").apply(
        lambda x: x.mean() if x.notna().sum() >= MIN_HOURLY else np.nan
    )

    return daily


def process_all():
    print("=" * 60)
    print("  Delhi AQI Preprocessing Pipeline")
    print("=" * 60)

    # Full date range index
    full_index = pd.date_range(DATE_START, DATE_END, freq="D")

    all_station_data = {}
    imputation_report = {}

    for station in STATIONS:
        print(f"\nProcessing: {station}")
        daily = load_and_clean_station(station)
        if daily is None:
            continue

        # Reindex to full date range
        daily = daily.reindex(full_index)

        station_imputed = {}

        for col in FEATURES:
            if col not in daily.columns:
                daily[col] = np.nan
                continue

            # Step 3: Forward/backward fill short gaps (<=3 days)
            daily[col] = daily[col].fillna(
                daily[col].interpolate(method="time", limit=SHORT_GAP)
            )

            # Step 4: Seasonal mean imputation for longer gaps
            daily[col], n_miss, n_imp = seasonal_mean_impute(daily[col])
            daily[col] = daily[col].fillna(daily[col].mean())  # final fallback
            station_imputed[col] = {
                "total_days": len(daily),
                "originally_missing": int(n_miss),
                "seasonally_imputed": int(n_imp),
                "pct_imputed": round(100 * n_imp / len(daily), 2),
            }

        # Step 5: Compute AQI
        daily["aqi"] = daily.apply(compute_aqi, axis=1)

        # Final AQI fill
        daily["aqi"] = daily["aqi"].fillna(
            daily["aqi"].interpolate(method="time", limit=SHORT_GAP)
        )
        daily["aqi"], n_miss_aqi, n_imp_aqi = seasonal_mean_impute(daily["aqi"])
        daily["aqi"] = daily["aqi"].clip(0, 500)

        imputation_report[station] = station_imputed

        # Coverage after processing
        aqi_coverage = daily["aqi"].notna().sum()
        aqi_pct = 100 * aqi_coverage / len(daily)
        print(f"  AQI coverage: {aqi_coverage}/{len(daily)} ({aqi_pct:.1f}%)")

        all_station_data[station] = daily

    # ── BUILD FEATURE MATRIX ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Building feature matrix")
    print("=" * 60)

    feature_cols = FEATURES + ["aqi"]  # 7 features

    # Shape: (n_days, n_stations, n_features)
    n_days     = len(full_index)
    n_stations = len(STATIONS)
    n_features = len(feature_cols)

    feature_matrix = np.full((n_days, n_stations, n_features), np.nan)

    station_order = []
    for s_idx, station in enumerate(STATIONS):
        if station not in all_station_data:
            print(f"  ✗ {station} missing from processed data")
            continue
        df = all_station_data[station]
        station_order.append(station)
        for f_idx, feat in enumerate(feature_cols):
            if feat in df.columns:
                feature_matrix[:, s_idx, f_idx] = df[feat].values

    # ── SAVE OUTPUTS ───────────────────────────────────────────────────────

    # 1. features_matrix.csv — flattened (days × stations × features)
    # Save as MultiIndex CSV for easy inspection
    rows = []
    for d_idx, date in enumerate(full_index):
        for s_idx, station in enumerate(station_order):
            row = {"date": date.strftime("%Y-%m-%d"), "station": station}
            for f_idx, feat in enumerate(feature_cols):
                row[feat] = feature_matrix[d_idx, s_idx, f_idx]
            rows.append(row)

    features_df = pd.DataFrame(rows)
    features_df.to_csv(os.path.join(OUTPUT_DIR, "features_matrix.csv"), index=False)
    print(f"\n  Saved features_matrix.csv — shape ({n_days}, {n_stations}, {n_features})")

    # 2. numpy array
    np.save(os.path.join(OUTPUT_DIR, "feature_array.npy"), feature_matrix)
    print(f"  Saved feature_array.npy — shape {feature_matrix.shape}")

    # 3. Station order
    with open(os.path.join(OUTPUT_DIR, "station_order.json"), "w") as f:
        json.dump(station_order, f, indent=2)
    print(f"  Saved station_order.json — {station_order}")

    # 4. Date index
    date_index = [d.strftime("%Y-%m-%d") for d in full_index]
    with open(os.path.join(OUTPUT_DIR, "date_index.json"), "w") as f:
        json.dump(date_index, f)
    print(f"  Saved date_index.json — {n_days} days")

    # 5. Imputation report (important for Reviewer 1)
    with open(os.path.join(OUTPUT_DIR, "imputation_report.json"), "w") as f:
        json.dump(imputation_report, f, indent=2)
    print(f"  Saved imputation_report.json")

    # ── FINAL COVERAGE REPORT ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Final Coverage Report")
    print("=" * 60)
    print(f"  {'Station':<20} {'AQI%':>6} {'PM25%':>6} {'PM10%':>6}")
    print(f"  {'-'*44}")

    for s_idx, station in enumerate(station_order):
        aqi_vals  = feature_matrix[:, s_idx, 6]
        pm25_vals = feature_matrix[:, s_idx, 0]
        pm10_vals = feature_matrix[:, s_idx, 1]
        aqi_pct  = 100 * np.sum(~np.isnan(aqi_vals))  / n_days
        pm25_pct = 100 * np.sum(~np.isnan(pm25_vals)) / n_days
        pm10_pct = 100 * np.sum(~np.isnan(pm10_vals)) / n_days
        print(f"  {station:<20} {aqi_pct:>5.1f}% {pm25_pct:>5.1f}% {pm10_pct:>5.1f}%")

    # Overall AQI NaN count
    total_cells = n_days * n_stations
    nan_cells   = np.sum(np.isnan(feature_matrix[:, :, 6]))
    print(f"\n  Total AQI cells : {total_cells}")
    print(f"  NaN AQI cells   : {nan_cells}")
    print(f"  AQI coverage    : {100*(1 - nan_cells/total_cells):.1f}%")
    print(f"\n  Feature matrix shape: {feature_matrix.shape}")
    print(f"  = ({n_days} days, {n_stations} stations, {n_features} features)")
    print("\n  Done.")


if __name__ == "__main__":
    process_all()