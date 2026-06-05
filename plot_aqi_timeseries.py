"""
plot_aqi_timeseries.py
Regenerates the AQI time series figure for the paper.
10 stations, 2019-2025, with train/val/test splits shown.
"""

import numpy as np
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime, timedelta

PROCESSED_DIR = "processed"
FIGURES_DIR   = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

# Load data
feature_array = np.load(os.path.join(PROCESSED_DIR, "feature_array.npy"))
with open(os.path.join(PROCESSED_DIR, "station_order.json")) as f:
    stations = json.load(f)
with open(os.path.join(PROCESSED_DIR, "date_index.json")) as f:
    date_index = json.load(f)
with open(os.path.join(PROCESSED_DIR, "dataset_info.json")) as f:
    info = json.load(f)

n_days, n_stations, n_features = feature_array.shape
AQI_IDX = 6

# Parse dates
dates = [datetime.strptime(d, "%Y-%m-%d") for d in date_index]

# Split boundaries (70/15/15 of 2215 sequences, starting at day 0)
# Train: 0 to 1549, Val: 1550 to 1881, Test: 1882 to end
# Add window offset (30 days) to get actual date boundaries
WINDOW = info["window"]
n_train = info["n_train"]
n_val   = info["n_val"]

val_start_idx  = n_train + WINDOW
test_start_idx = n_train + n_val + WINDOW

val_date  = dates[val_start_idx]
test_date = dates[test_start_idx]

# AQI category colors and bands
BANDS = [
    (0,   50,  "#00b050", "Good (0-50)"),
    (50,  100, "#92d050", "Satisfactory (51-100)"),
    (100, 200, "#ffff00", "Moderate (101-200)"),
    (200, 300, "#ff9900", "Poor (201-300)"),
    (300, 400, "#ff0000", "Very Poor (301-400)"),
    (400, 500, "#c00000", "Severe (401-500)"),
]

# Station display names
DISPLAY = {
    "anand_vihar":    "Anand Vihar",
    "bawana":         "Bawana",
    "chandni_chowk":  "Chandni Chowk",
    "dwarka_sector8": "Dwarka Sector-8",
    "indirapuram":    "Indirapuram",
    "lodhi_road":     "Lodhi Road",
    "loni":           "Loni",
    "rohini":         "Rohini",
    "sector1_noida":  "Sector-1 Noida",
    "wazirpur":       "Wazirpur",
}

# Layout: 4 rows x 3 cols = 12 panels, 10 stations + 1 legend panel + 1 empty
fig, axes = plt.subplots(4, 3, figsize=(18, 14))
axes_flat = axes.flatten()

for s_idx, station in enumerate(stations):
    ax = axes_flat[s_idx]
    aqi = feature_array[:, s_idx, AQI_IDX]

    # AQI category background bands
    for lo, hi, color, _ in BANDS:
        ax.axhspan(lo, hi, alpha=0.15, color=color, linewidth=0)

    # Plot AQI line
    ax.plot(dates, aqi, color="#1f77b4", linewidth=0.6, alpha=0.85)

    # Split lines
    ax.axvline(val_date,  color="orange", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.axvline(test_date, color="red",    linestyle="--", linewidth=1.2, alpha=0.8)

    ax.set_title(DISPLAY.get(station, station), fontsize=10, fontweight="bold")
    ax.set_ylim(0, 520)
    ax.set_xlim(dates[0], dates[-1])
    ax.set_ylabel("AQI", fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    ax.grid(True, alpha=0.2, linewidth=0.4)

    # X axis: show only years
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

# Legend panel (panel 11, index 10)
ax_leg = axes_flat[10]
ax_leg.axis("off")
handles = []
for lo, hi, color, label in BANDS:
    handles.append(mpatches.Patch(color=color, alpha=0.6, label=label))
handles.append(plt.Line2D([0],[0], color="orange", linestyle="--", linewidth=1.5, label="Val start"))
handles.append(plt.Line2D([0],[0], color="red",    linestyle="--", linewidth=1.5, label="Test start"))
ax_leg.legend(handles=handles, loc="center", fontsize=9, frameon=True,
              title="AQI Category / Splits", title_fontsize=9)

# Hide last empty panel
axes_flat[11].axis("off")

plt.suptitle("Delhi Station AQI Time Series (2019-2025)\nTrain | Val | Test splits shown",
             fontsize=13, fontweight="bold", y=1.01)

plt.tight_layout()
out_path = os.path.join(FIGURES_DIR, "aqi_timeseries.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {out_path}")