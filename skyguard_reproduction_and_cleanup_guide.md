# SkyGuard AI — Repository Reproduction, Usage & Cleanup Guide

> [!NOTE]
> This guide documents the git-ready, lossless Parquet repository structure pushed to `origin/main` at commit `537042a` (`https://github.com/PARANJOTHI-R/SkyGuard---Ai-assisted-AWS.git`), reducing local disk usage from **~5.59 GB** to **~294.94 MB** while keeping full reproducibility.

---

## 1. Quick Start From a Fresh Git Clone

You do **not** need any external local files or manual data downloads after cloning.

### Clone & Install Dependencies

**Windows (PowerShell):**
```powershell
git clone https://github.com/PARANJOTHI-R/SkyGuard---Ai-assisted-AWS.git
cd SkyGuard---Ai-assisted-AWS
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone https://github.com/PARANJOTHI-R/SkyGuard---Ai-assisted-AWS.git
cd SkyGuard---Ai-assisted-AWS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- Root dependencies are defined in [requirements.txt](file:///d:/Development/Eureka/requirements.txt).
- Component-specific dependency files are also maintained in [requirements.txt](file:///d:/Development/Eureka/skyguard/requirements.txt) (SkyGuard pipeline) and [requirements.txt](file:///d:/Development/Eureka/tamilnadu_weather_python/tamilnadu_weather_python/requirements.txt) (FastAPI dashboard).

---

## 2. Running the Web Dashboard Immediately

The repository includes compact, lossless `zstd` Parquet datasets so both **Live Monitoring** and **SkyGuard Historical Demo** modes work immediately after cloning:

```powershell
cd tamilnadu_weather_python\tamilnadu_weather_python
python main.py
```

Open `http://127.0.0.1:8000` in your browser.

### How Data Loading Works in [main.py](file:///d:/Development/Eureka/tamilnadu_weather_python/tamilnadu_weather_python/main.py)
- Paths are resolved relative to the repository root (`REPO_ROOT` / `SKYGUARD_DIR`), with no hardcoded drive paths.
- `_load_dataset()` automatically checks for regenerated `.csv` files first and falls back to the tracked `.parquet` files (`tamilnadu_2024_normalized.parquet`, `tamilnadu_2024_fusion.parquet`, `tamilnadu_2024_health.parquet`), plus [locations.csv](file:///d:/Development/Eureka/skyguard/data/metadata/locations.csv) and `skyguard/phase10/results/phase10_*_erode.csv`.
- Key verified endpoints:
  - `GET /` — Dashboard UI
  - `GET /api/health` & `GET /api/cities`
  - `GET /api/skyguard/mapping` & `GET /api/skyguard/cases`
  - `GET /api/skyguard/history/{station_id}/{date_str}` — Precomputed historical + Phase 10 Erode cases
  - `GET /api/weather/{city_key}` & `GET /api/skyguard/live/{city_key}` — Live Open-Meteo integration (requires internet access to `api.open-meteo.com`)

---

## 3. Regenerating All Pipeline Datasets (Optional)

All intermediate and output CSVs (~3.8 GB uncompressed) are excluded from Git via [.gitignore](file:///d:/Development/Eureka/.gitignore) and can be regenerated deterministically from the tracked raw Parquet files in `Tamilnadu_dataset/`.

### Run Full Pipeline (Phases 2–8)
From the repository root:
```powershell
python skyguard\run_pipeline.py
```

### Run Full Pipeline + Phase 10 Synthetic Fault-Injection Evaluation
```powershell
python skyguard\run_pipeline.py --with-phase10
```

[run_pipeline.py](file:///d:/Development/Eureka/skyguard/run_pipeline.py) executes the stages in order:

```mermaid
flowchart LR
    RAW["Tamilnadu_dataset/*.parquet"] --> P2["Phase 2: normalize.py"]
    P2 --> P3["Phase 3: features.py"]
    P2 --> P6["Phase 6: peer.py"]
    P3 --> P4["Phase 4: physics.py"]
    P3 --> P5["Phase 5: statistical.py"]
    P4 --> P7["Phase 7: fusion.py"]
    P5 --> P7
    P6 --> P7
    P7 --> P8["Phase 8: health.py"]
    P2 --> P10["Phase 10: evaluator.py (optional)"]
```

- [normalize.py](file:///d:/Development/Eureka/skyguard/src/normalize.py) streams `.csv` or `.parquet` raw inputs in chunks (`pyarrow.parquet.ParquetFile.iter_batches`) to keep RAM usage low.
- [data_loader.py](file:///d:/Development/Eureka/skyguard/src/data_loader.py) resolves `.csv` if present or falls back to `.parquet` (`load_normalized`).

---

## 4. Repository Storage Architecture & Space Savings

| Directory / Component | Before Cleanup | After Cleanup | What Is Tracked in Git |
|---|---:|---:|---|
| `skyguard/` | 3,934.70 MB | **28.64 MB** | Source code, [run_pipeline.py](file:///d:/Development/Eureka/skyguard/run_pipeline.py), `data/metadata/*`, `phase10/results/*`, and 2024 `.parquet` files |
| `.git/` | 1,303.06 MB | **145.82 MB** | Clean history (`6e78ab4` -> `537042a`) with no giant CSV blobs |
| `Tamilnadu_dataset/` | 441.46 MB | **120.35 MB** | `Weather_Final_data_2023_imputed.parquet` (52.83 MB) & `2024_imputed.parquet` (67.52 MB) |
| `tamilnadu_weather_python/` | 42.97 MB | **0.13 MB** | FastAPI backend, static frontend, requirements, technical docs |
| **Total** | **~5,588 MB** | **~294.94 MB** | **~5.29 GB saved (~94.7% reduction)** |

### Tracked Parquet Files (Lossless `zstd`)
- [Weather_Final_data_2023_imputed.parquet](file:///d:/Development/Eureka/Tamilnadu_dataset/Weather_Final_data_2023_imputed.parquet) — 52.83 MB (615,300 rows × 35 cols)
- [Weather_Final_data_2024_imputed.parquet](file:///d:/Development/Eureka/Tamilnadu_dataset/Weather_Final_data_2024_imputed.parquet) — 67.52 MB (768,600 rows × 35 cols)
- [tamilnadu_2024_normalized.parquet](file:///d:/Development/Eureka/skyguard/data/normalized/tamilnadu_2024_normalized.parquet) — 11.45 MB (768,600 rows × 11 cols)
- [tamilnadu_2024_fusion.parquet](file:///d:/Development/Eureka/skyguard/data/fusion/tamilnadu_2024_fusion.parquet) — 15.73 MB (768,600 rows × 17 cols)
- [tamilnadu_2024_health.parquet](file:///d:/Development/Eureka/skyguard/data/health/tamilnadu_2024_health.parquet) — 0.48 MB (768,600 rows × 14 cols)

> [!TIP]
> Every tracked file is under GitHub's 100 MB hard limit. The two raw `Tamilnadu_dataset/*.parquet` files trigger GitHub's > 50 MB soft warning on push, which does not block `git push` or `git clone`.

---

## 5. Freeing Disk Space After Running the Pipeline Locally

If you run [run_pipeline.py](file:///d:/Development/Eureka/skyguard/run_pipeline.py) locally and want to reclaim the ~3.9 GB of generated CSVs afterward without affecting Git or the dashboard:

```powershell
Remove-Item -Force `
  "Tamilnadu_dataset\*.csv", `
  "skyguard\data\normalized\*.csv", `
  "skyguard\data\features\*.csv", `
  "skyguard\data\physics\*.csv", `
  "skyguard\data\statistical\*.csv", `
  "skyguard\data\peer\*.csv", `
  "skyguard\data\fusion\*.csv", `
  "skyguard\data\health\*.csv" -ErrorAction SilentlyContinue
```

> [!CAUTION]
> Never delete `*.parquet` files, `skyguard/data/metadata/*`, or `skyguard/phase10/results/*`, as those are the tracked datasets required for out-of-the-box execution.

---

## 6. Verification Checklist

Run these checks anytime after pulling or modifying code:

1. **Detector unit tests** (run from `skyguard/`):
   ```powershell
   python src\physics.py
   python src\statistical.py
   python src\peer.py
   python src\fusion.py
   python src\health.py
   ```
2. **Data loader self-test**:
   ```powershell
   python skyguard\src\data_loader.py
   ```
3. **Git cleanliness check**:
   ```powershell
   git status -sb
   ```
