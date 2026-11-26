# SkyGuard — AI-Assisted AWS Anomaly Detection & Tamil Nadu Weather Dashboard

SkyGuard AI evaluates meteorological observations across physical bounds, historical statistical baselines, and geographic peer consensus, paired with a FastAPI + Vanilla JS dashboard for live Open-Meteo monitoring and historical analysis.

## Repository Structure

- `Tamilnadu_dataset/` — Lossless Parquet (`zstd`) raw 2023/2024 Tamil Nadu gridded datasets
- `skyguard/src/` — Deterministic multi-layer anomaly detection pipeline (Phases 2–8)
- `skyguard/phase10/` — Synthetic fault-injection evaluation framework and precomputed Erode demo results
- `skyguard/data/` — Metadata (`metadata/`) plus compact lossless Parquet files for immediate dashboard startup
- `tamilnadu_weather_python/tamilnadu_weather_python/` — FastAPI backend and frontend dashboard

## Quick Start (From Fresh Clone)

### 1. Create a virtual environment & install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*

### 2. Run the Web Dashboard Immediately

The repository includes the compact lossless Parquet datasets needed for both **Live Monitoring** and **SkyGuard Historical Demo** modes out of the box:

```powershell
cd tamilnadu_weather_python/tamilnadu_weather_python
python main.py
```

Open http://127.0.0.1:8000 in your browser.

### 3. Regenerate the Full Pipeline CSVs (Optional)

Intermediate CSVs (`features`, `physics`, `statistical`, `peer`, `normalized`, `fusion`, `health`) are excluded from Git to save ~3.8 GB. To regenerate every pipeline CSV locally from `Tamilnadu_dataset/*.parquet`:

```powershell
python skyguard/run_pipeline.py
```

To also re-run Phase 10 synthetic evaluation:

```powershell
python skyguard/run_pipeline.py --with-phase10
```
