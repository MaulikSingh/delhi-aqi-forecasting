# ST-GAT-Transformer-BiLSTM: Spatiotemporal AQI Forecasting for Delhi

A hybrid deep learning model for multi-day Air Quality Index (AQI) forecasting across Delhi's CPCB monitoring network. Combines Graph Attention Networks (spatial), Transformer encoders (temporal), and Bidirectional LSTM decoders in a single end-to-end pipeline.

**Paper:** *Spatiotemporal AQI Forecasting for Delhi Using a Hybrid Graph Attention Network with Transformer and Bidirectional LSTM* — submitted to Journal of the Indian Institute of Science (Springer).

**Authors:** Maulik Singh Bisht, Rahul Kumar Singh — Department of CINTEL, SRMIST Kattankulathur

---

## Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Persistence baseline | 36.97 | 32.07 | 0.928 |
| BiLSTM only | 19.00 | 28.72 | 0.941 |
| Transformer + BiLSTM | 16.77 | 24.84 | 0.956 |
| GAT + BiLSTM | 25.50 | 34.76 | 0.913 |
| **ST-GAT-Transformer-BiLSTM (full)** | **24.47** | **37.09** | **0.904** |

- **Test set:** February 2024 – February 2025 (333 samples)
- **R² = 0.904** — best variance explanation of all variants
- **98.1%** within-one-band AQI category accuracy

---

## Architecture

```
Input (B, 30, 10, 7)
    ↓
Hybrid Adjacency Matrix  [A = α·A₀ + (1-α)·σ(Aₗ)]
    ↓
Multi-Head GAT Encoder   [K=4 heads, spatial]
    ↓
Transformer Encoder      [8 heads, 3 layers, temporal]
    ↓
BiLSTM Decoder           [2 layers, bidirectional]
    ↓
Output (B, 7, 10)        [7-day AQI forecast, 10 stations]
```

---

## Data

- **Source:** OpenAQ API v3 (`/v3/sensors/{id}/hours` endpoint)
- **Stations:** 10 Delhi CPCB monitoring stations
- **Period:** January 2019 – February 2025
- **Features:** PM2.5, PM10, NO2, SO2, O3, CO, AQI (7 features)
- **Resolution:** Daily averages (min. 4 hourly readings per day)

**Station IDs (OpenAQ location IDs):**

| Station | Location ID |
|---|---|
| Anand Vihar | 8472 |
| Bawana | 11603 |
| Chandni Chowk | 6931 |
| Dwarka Sector-8 | 6924 |
| Indirapuram | 8235 |
| Lodhi Road | 7005 |
| Loni | 8239 |
| Rohini | 10831 |
| Sector-1 Noida | 6980 |
| Wazirpur | 8915 |

---

## Setup

**Requirements:** Python 3.12, CUDA-compatible GPU recommended

```bash
# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Pipeline

Run scripts in this order:

### Step 1 — Download data
```bash
# Add your OpenAQ API key (free at explore.openaq.org/register)
# Edit API_KEY in download_hourly.py first
python download_hourly.py
```
Runtime: ~45 minutes. Saves one CSV per station in `raw_station_data/`.

### Step 2 — Preprocess
```bash
python preprocess.py
```
Resamples to daily, fills gaps, computes AQI. Saves to `processed/`.

### Step 3 — Build graph
```bash
pip install matplotlib
python build_graph.py
```
Computes Haversine distances, builds 10×10 adjacency matrix. Saves `A0_static.npy`.

### Step 4 — Build dataset
```bash
python build_dataset.py
```
Creates 30-day → 7-day sliding windows. Train/val/test split: 70/15/15.

### Step 5 — Sanity check model
```bash
python model.py
```
Verifies input/output shapes and gradient flow. Should print `Gradient check: PASSED`.

### Step 6 — Train
```bash
python train.py
```
Runtime: ~90 minutes on GPU. Best checkpoint saved to `checkpoints/best_model.pth`.

### Step 7 — Evaluate
```bash
python evaluate.py
```
Generates all metrics and figures in `figures/`.

### Step 8 — Ablation study (optional)
```bash
python ablation.py
```
Trains 3 architectural variants (~60 minutes).

---

## Hyperparameters

| Parameter | Value |
|---|---|
| Input window | 30 days |
| Forecast horizon | 7 days |
| Model dimension | 128 |
| GAT heads | 4 |
| Transformer heads | 8 |
| Transformer layers | 3 |
| BiLSTM hidden | 64 per direction |
| Learning rate | 1e-3 |
| Batch size | 16 |
| Early stopping patience | 20 |
| Parameters | 812,140 |

---

## Repository Structure

```
├── download_hourly.py      # Data collection from OpenAQ API
├── preprocess.py           # Cleaning, resampling, AQI computation
├── build_graph.py          # Geographic adjacency matrix
├── build_dataset.py        # Sliding window dataset construction
├── model.py                # ST-GAT-Transformer-BiLSTM architecture
├── train.py                # Training loop with early stopping
├── evaluate.py             # Test set evaluation and figures
├── ablation.py             # Ablation study variants
├── imputation_sensitivity.py # Preprocessing sensitivity analysis
├── plot_aqi_timeseries.py  # AQI time series visualisation
├── requirements.txt
└── README.md
```

---

## Citation

If you use this code, please cite:

```
Bisht, M. S., & Singh, R. K. (2025). Spatiotemporal AQI Forecasting for Delhi
Using a Hybrid Graph Attention Network with Transformer and Bidirectional LSTM.
Published by Elsevier https://www.sciencedirect.com/science/article/pii/S3051253026000099
```

---

## License

MIT License
