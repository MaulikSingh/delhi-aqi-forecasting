"""
build_graph.py
Builds the static geographic adjacency matrix A0
using Haversine distance + Gaussian decay.
Also updates feature_array.npy to drop vasundhra (10 stations).

Outputs:
  processed/A0_static.npy       (10x10)
  processed/station_order.json  (updated, 10 stations)
  processed/feature_array.npy   (updated, 2251x10x7)
  processed/adjacency_heatmap.png
  processed/adjacency_map.png
"""

import numpy as np
import json
import os
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── CONFIG ─────────────────────────────────────────────────────────────────
PROCESSED_DIR = "processed"

# Gaussian decay params (from original paper)
SIGMA     = 10.0   # km — controls weight dropoff speed
THRESHOLD = 50.0   # km — beyond this, stations disconnected (weight=0)

# Drop vasundhra
DROP_STATIONS = ["vasundhra"]

# Station coordinates (lat, lon)
COORDS = {
    "anand_vihar":    (28.6469, 77.3160),
    "bawana":         (28.7774, 77.0372),
    "chandni_chowk":  (28.6563, 77.2300),
    "dwarka_sector8": (28.5672, 77.0687),
    "indirapuram":    (28.6412, 77.3509),
    "lodhi_road":     (28.5921, 77.2274),
    "loni":           (28.7500, 77.2890),
    "rohini":         (28.7480, 77.1170),
    "sector1_noida":  (28.5932, 77.3375),
    "wazirpur":       (28.7027, 77.1640),
}

# ── HAVERSINE ──────────────────────────────────────────────────────────────

def haversine(lat1, lon1, lat2, lon2):
    """Distance in km between two GPS points."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi   = math.radians(lat2 - lat1)
    dlambda= math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return R * 2 * math.asin(math.sqrt(a))


def gaussian_weight(dist_km, sigma=SIGMA, threshold=THRESHOLD):
    """Gaussian decay weight. Zero if beyond threshold."""
    if dist_km > threshold:
        return 0.0
    return math.exp(-(dist_km**2) / (sigma**2))


# ── MAIN ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Building Adjacency Matrix")
    print("=" * 60)

    # Load current station order
    with open(os.path.join(PROCESSED_DIR, "station_order.json")) as f:
        station_order = json.load(f)

    # Drop vasundhra
    station_order = [s for s in station_order if s not in DROP_STATIONS]
    N = len(station_order)
    print(f"  Stations ({N}): {station_order}")

    # Update feature array — drop vasundhra slice
    feature_array = np.load(os.path.join(PROCESSED_DIR, "feature_array.npy"))
    print(f"  Feature array before: {feature_array.shape}")

    # Load full station order to find vasundhra index
    with open(os.path.join(PROCESSED_DIR, "station_order.json")) as f:
        full_order = json.load(f)

    keep_indices = [i for i, s in enumerate(full_order) if s not in DROP_STATIONS]
    feature_array = feature_array[:, keep_indices, :]
    print(f"  Feature array after : {feature_array.shape}")

    # ── BUILD DISTANCE MATRIX ──────────────────────────────────────────────
    print(f"\n  Computing {N}x{N} Haversine distance matrix...")
    dist_matrix   = np.zeros((N, N))
    weight_matrix = np.zeros((N, N))

    for i, s1 in enumerate(station_order):
        for j, s2 in enumerate(station_order):
            if i == j:
                dist_matrix[i, j]   = 0.0
                weight_matrix[i, j] = 1.0
            else:
                lat1, lon1 = COORDS[s1]
                lat2, lon2 = COORDS[s2]
                d = haversine(lat1, lon1, lat2, lon2)
                dist_matrix[i, j]   = d
                weight_matrix[i, j] = gaussian_weight(d)

    # ── CONNECTIVITY STATS ─────────────────────────────────────────────────
    print("\n  Connectivity per station:")
    print(f"  {'Station':<20} {'Neighbors':>9} {'Min W':>7} {'Max W':>7}")
    print(f"  {'-'*48}")
    for i, s in enumerate(station_order):
        row = weight_matrix[i].copy()
        row[i] = 0  # exclude self
        neighbors = np.sum(row > 0)
        if neighbors > 0:
            print(f"  {s:<20} {int(neighbors):>9} {row[row>0].min():>7.3f} {row.max():>7.3f}")
        else:
            print(f"  {s:<20} {int(neighbors):>9}   (isolated!)")

    # Some example pairs
    print("\n  Example distance pairs:")
    pairs = [
        ("rohini", "wazirpur"),
        ("rohini", "bawana"),
        ("bawana", "indirapuram"),
        ("lodhi_road", "dwarka_sector8"),
    ]
    for s1, s2 in pairs:
        if s1 in station_order and s2 in station_order:
            i, j = station_order.index(s1), station_order.index(s2)
            print(f"    {s1} ↔ {s2}: {dist_matrix[i,j]:.1f}km  weight={weight_matrix[i,j]:.3f}")

    # ── SAVE ───────────────────────────────────────────────────────────────
    A0_path = os.path.join(PROCESSED_DIR, "A0_static.npy")
    np.save(A0_path, weight_matrix)
    print(f"\n  Saved A0_static.npy — shape {weight_matrix.shape}")

    # Update feature array and station order
    np.save(os.path.join(PROCESSED_DIR, "feature_array.npy"), feature_array)
    with open(os.path.join(PROCESSED_DIR, "station_order.json"), "w") as f:
        json.dump(station_order, f, indent=2)
    print(f"  Updated feature_array.npy — shape {feature_array.shape}")
    print(f"  Updated station_order.json — {N} stations")

    # Save distance matrix too
    np.save(os.path.join(PROCESSED_DIR, "distance_matrix.npy"), dist_matrix)

    # ── PLOTS ──────────────────────────────────────────────────────────────
    # 1. Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(weight_matrix, cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xticklabels([s.replace("_", "\n") for s in station_order],
                       fontsize=8, rotation=45, ha="right")
    ax.set_yticklabels([s.replace("_", " ") for s in station_order], fontsize=8)
    plt.colorbar(im, ax=ax, label="Adjacency Weight")
    ax.set_title("Static Geographic Adjacency Matrix A₀\n"
                 f"(Haversine distance, Gaussian decay σ={SIGMA}km, threshold={THRESHOLD}km)",
                 fontsize=11)
    # Add weight values
    for i in range(N):
        for j in range(N):
            ax.text(j, i, f"{weight_matrix[i,j]:.2f}",
                    ha="center", va="center", fontsize=6,
                    color="white" if weight_matrix[i,j] > 0.5 else "black")
    plt.tight_layout()
    heatmap_path = os.path.join(PROCESSED_DIR, "adjacency_heatmap.png")
    plt.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved adjacency_heatmap.png")

    # 2. Geographic map
    fig, ax = plt.subplots(figsize=(10, 9))
    lats = [COORDS[s][0] for s in station_order]
    lons = [COORDS[s][1] for s in station_order]

    # Draw edges
    for i in range(N):
        for j in range(i+1, N):
            w = weight_matrix[i, j]
            if w > 0:
                ax.plot([lons[i], lons[j]], [lats[i], lats[j]],
                        "b-", alpha=w*0.8, linewidth=w*3)

    # Draw nodes
    ax.scatter(lons, lats, s=150, c="red", zorder=5, edgecolors="black")
    for i, s in enumerate(station_order):
        ax.annotate(s.replace("_", "\n"),
                    (lons[i], lats[i]),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=7)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Delhi CPCB Station Graph\n"
                 "(Edge thickness ∝ adjacency weight)",
                 fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    map_path = os.path.join(PROCESSED_DIR, "adjacency_map.png")
    plt.savefig(map_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved adjacency_map.png")

    print("\n" + "=" * 60)
    print("  Graph build complete.")
    print(f"  N stations : {N}")
    print(f"  A0 shape   : {weight_matrix.shape}")
    print(f"  Non-zero edges: {np.sum(weight_matrix > 0) - N} (excl. self-loops)")
    print("=" * 60)


if __name__ == "__main__":
    main()