"""
OpenAQ Delhi AQI Data Downloader
Uses /v3/sensors/{id}/hours endpoint - no row cap, pre-aggregated hourly data
Saves one clean CSV per station
Resumable - skips already downloaded stations
"""

import requests
import pandas as pd
import numpy as np
import os
import time
from datetime import datetime

# ── CONFIG ─────────────────────────────────────────────────────────────────
API_KEY = "YOUR_OPENAQ_API_KEY"  # Get free key at explore.openaq.org/register
HEADERS = {"X-API-Key": API_KEY}
BASE_URL = "https://api.openaq.org/v3"

OUTPUT_DIR = "raw_station_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Date range
DATE_FROM = "2019-01-01T00:00:00Z"
DATE_TO   = "2025-03-01T00:00:00Z"

# Target parameters
TARGET_PARAMS = ["pm25", "pm10", "no2", "so2", "o3", "co"]

# ── STATION LOCATION IDs ────────────────────────────────────────────────────
# From original project (location 5743 was France - excluded)
STATIONS = {
    "anand_vihar":    {"location_id": 8472,  "lat": 28.6469, "lon": 77.3160},
    "bawana":         {"location_id": 11603, "lat": 28.7774, "lon": 77.0372},
    "chandni_chowk":  {"location_id": 6931,  "lat": 28.6563, "lon": 77.2300},
    "dwarka_sector8": {"location_id": 6924,  "lat": 28.5672, "lon": 77.0687},
    "indirapuram":    {"location_id": 8235,  "lat": 28.6412, "lon": 77.3509},
    "jahangirpuri":   {"location_id": 5694,  "lat": 28.7280, "lon": 77.1628},
    "lodhi_road":     {"location_id": 7005,  "lat": 28.5921, "lon": 77.2274},
    "loni":           {"location_id": 8239,  "lat": 28.7500, "lon": 77.2890},
    "okhla_phase2":   {"location_id": 17,    "lat": 28.5494, "lon": 77.2700},
    "rohini":         {"location_id": 10831, "lat": 28.7480, "lon": 77.1170},
    "sector1_noida":  {"location_id": 6980,  "lat": 28.5932, "lon": 77.3375},
    "vasundhra":      {"location_id": 5665,  "lat": 28.6468, "lon": 77.3520},
    "wazirpur":       {"location_id": 8915,  "lat": 28.7027, "lon": 77.1640},
}

# ── HELPERS ─────────────────────────────────────────────────────────────────

def get_sensors_for_location(location_id):
    """Get all sensor IDs for a location, grouped by parameter."""
    url = f"{BASE_URL}/locations/{location_id}/sensors"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        if resp.status_code != 200:
            print(f"    ⚠ Could not fetch sensors for location {location_id}: {resp.status_code}")
            return {}
        data = resp.json()
        sensors = {}
        for s in data.get("results", []):
            param = s["parameter"]["name"].lower()
            if param in TARGET_PARAMS:
                if param not in sensors:
                    sensors[param] = []
                sensors[param].append(s["id"])
        return sensors
    except Exception as e:
        print(f"    ⚠ Error fetching sensors: {e}")
        return {}


def fetch_hours_for_sensor(sensor_id, date_from, date_to):
    """
    Fetch all hourly records for a sensor between date_from and date_to.
    Paginates automatically. Returns list of {datetime, value} dicts.
    """
    all_records = []
    page = 1
    limit = 1000

    while True:
        url = f"{BASE_URL}/sensors/{sensor_id}/hours"
        params = {
            "datetime_from": date_from,
            "datetime_to":   date_to,
            "limit":         limit,
            "page":          page,
        }
        try:
            resp = requests.get(url, headers=HEADERS, params=params, timeout=60)
            if resp.status_code == 429:
                print("    ⚠ Rate limited, sleeping 60s...")
                time.sleep(60)
                continue
            if resp.status_code != 200:
                print(f"    ⚠ Sensor {sensor_id} page {page}: HTTP {resp.status_code}")
                break
            data = resp.json()
            results = data.get("results", [])
            if not results:
                break
            for r in results:
                dt = r.get("period", {}).get("datetimeFrom", {}).get("utc") or \
                     r.get("datetime", {}).get("utc", "")
                val = r.get("value")
                if dt and val is not None:
                    all_records.append({"datetime": dt, "value": float(val)})
            # If fewer results than limit, we're done
            if len(results) < limit:
                break
            page += 1
            time.sleep(0.3)  # be polite to API
        except Exception as e:
            print(f"    ⚠ Error fetching sensor {sensor_id} page {page}: {e}")
            break

    return all_records


def fetch_parameter_for_location(location_id, sensor_ids, param_name):
    """
    Fetch data for a parameter by merging old + new sensors.
    Old sensors (small IDs < 100000) tend to cover 2019-2022.
    New sensors (large IDs) tend to cover 2023-2025.
    Merge and deduplicate by datetime.
    """
    all_records = []
    for sid in sensor_ids:
        print(f"      sensor {sid}...")
        records = fetch_hours_for_sensor(sid, DATE_FROM, DATE_TO)
        all_records.extend(records)
        print(f"        → {len(records)} records")

    if not all_records:
        return pd.Series(dtype=float, name=param_name)

    df = pd.DataFrame(all_records)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.drop_duplicates(subset="datetime")
    df = df.set_index("datetime").sort_index()
    return df["value"].rename(param_name)


# ── MAIN ─────────────────────────────────────────────────────────────────────

def download_station(station_name, location_id, lat, lon):
    out_path = os.path.join(OUTPUT_DIR, f"{station_name}.csv")
    if os.path.exists(out_path):
        print(f"  ✓ {station_name} already downloaded, skipping")
        return

    print(f"\n{'='*60}")
    print(f"  Downloading: {station_name} (location_id={location_id})")
    print(f"{'='*60}")

    # Get sensor IDs
    sensors = get_sensors_for_location(location_id)
    if not sensors:
        print(f"  ✗ No sensors found for {station_name}, skipping")
        return

    print(f"  Found sensors: { {p: len(s) for p, s in sensors.items()} }")

    # Fetch each parameter
    param_series = []
    for param in TARGET_PARAMS:
        if param in sensors:
            print(f"  Fetching {param}...")
            s = fetch_parameter_for_location(location_id, sensors[param], param)
            if not s.empty:
                param_series.append(s)
                print(f"    → {len(s)} hourly records for {param}")
            else:
                print(f"    → No data for {param}")
        else:
            print(f"  ⚠ No sensor for {param} at {station_name}")

    if not param_series:
        print(f"  ✗ No data at all for {station_name}, skipping")
        return

    # Merge all parameters on datetime index
    df = pd.concat(param_series, axis=1)
    df.index.name = "datetimeUtc"
    df["station_name"] = station_name
    df["lat"] = lat
    df["lon"] = lon
    df["location_id"] = location_id

    # Save
    df.to_csv(out_path)

    # Coverage report
    total = len(df)
    print(f"\n  ✓ Saved {station_name}.csv — {total} hourly timestamps")
    for param in TARGET_PARAMS:
        if param in df.columns:
            coverage = df[param].notna().sum()
            pct = 100 * coverage / total if total > 0 else 0
            print(f"    {param:8s}: {coverage:6d} / {total} ({pct:.1f}%)")


def main():
    print("=" * 60)
    print("  OpenAQ Delhi Data Collection — 2019 to 2025")
    print("=" * 60)
    print(f"  Output directory : {OUTPUT_DIR}")
    print(f"  Date range       : {DATE_FROM} → {DATE_TO}")
    print(f"  Stations         : {len(STATIONS)}")
    print(f"  Parameters       : {TARGET_PARAMS}")
    print()

    # Validate API key first
    print("Validating API key...")
    test = requests.get(f"{BASE_URL}/locations/8472", headers=HEADERS, timeout=15)
    if test.status_code == 200:
        print("✓ API key is valid!\n")
    else:
        print(f"✗ API key failed: {test.status_code} — {test.text}")
        return

    for station_name, info in STATIONS.items():
        download_station(
            station_name=station_name,
            location_id=info["location_id"],
            lat=info["lat"],
            lon=info["lon"],
        )
        time.sleep(1)  # pause between stations

    print("\n" + "=" * 60)
    print("  All stations processed.")
    print(f"  CSVs saved to: {OUTPUT_DIR}/")
    print("=" * 60)

    # Final summary
    print("\nFinal coverage summary:")
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        if fname.endswith(".csv"):
            path = os.path.join(OUTPUT_DIR, fname)
            df = pd.read_csv(path, index_col=0)
            total = len(df)
            pm25_pct = 100 * df["pm25"].notna().sum() / total if "pm25" in df.columns and total > 0 else 0
            print(f"  {fname:35s}: {total:6d} rows, PM2.5={pm25_pct:.0f}%")


if __name__ == "__main__":
    main()