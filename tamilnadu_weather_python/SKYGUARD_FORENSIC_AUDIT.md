# SKYGUARD AI — FORENSIC IMPLEMENTATION AUDIT

## 1. Executive Summary
This forensic audit reviews the current implementation of the SkyGuard AI project. The codebase consists of a FastAPI backend and a vanilla HTML/JS frontend. While the UI presents a polished, coherent dashboard for "Intelligent Anomaly Detection for Weather Monitoring Stations", the underlying data pipeline reveals significant compromises made for the demo. Most notably, the system does not use actual AWS (Automatic Weather Station) telemetry; live data is sourced from the Open-Meteo API (weather model data), and historical data is loaded from precomputed CSVs (likely a gridded reanalysis dataset). Furthermore, the live anomaly detection engine uses an overly simplistic all-time median baseline, which ignores diurnal and seasonal cycles, risking massive false positives if deployed as-is.

## 2. Current Architecture
**Frontend**: 
- `static/index.html` (HTML structure, UI templates)
- `static/style.css` (Styling)
- `static/app.js` (Client-side logic, API fetching, DOM manipulation)

**Backend**:
- `main.py` (FastAPI application handling routing, data loading, and simplistic live anomaly calculation)

**Data Layer**:
- In-memory Pandas DataFrames loaded on startup from static CSV files.
- In-memory dictionary cache for live Open-Meteo responses.

## 3. Actual Data Sources
**A. LIVE**: 
- **Source**: `https://api.open-meteo.com/v1/forecast`
- **Type**: LIVE / MODEL OUTPUT
- **Usage**: Displayed in Live mode and used for Live SkyGuard analysis.
- **Note**: This is not raw AWS telemetry. It is model-derived weather data.

**B. HISTORICAL**:
- **Source**: `tamilnadu_2024_fusion.csv`, `tamilnadu_2024_health.csv`, `tamilnadu_2024_normalized.csv`
- **Type**: HISTORICAL / PRECOMPUTED / GRIDDED
- **Usage**: Supplies the historical baseline for live mode, and full precomputed results for historical mode.
- **Note**: The station IDs (e.g., `TN_11.159999_77.4`) indicate this is a 0.25-degree gridded dataset (like ERA5), not individual weather stations.

## 4. City → Station Mapping
The mapping connects frontend city selections to both Open-Meteo coordinates and Historical Station IDs.
- **Tiruppur**: Open-Meteo (`11.1085, 77.3411`) ↔ Historical Station (`TN_11.159999_77.4`)
- **Coimbatore**: Open-Meteo (`11.0168, 76.9558`) ↔ Historical Station (`TN_11.039999_76.92`)
- **Chennai**: Open-Meteo (`13.0827, 80.2707`) ↔ Historical Station (`TN_13.079999_80.28`)

**Findings**:
1. There is one representative station per city.
2. The Live Open-Meteo coordinates are **NOT** the exact same coordinates as the historical stations. 
3. The UI displays the city name, but historical data evaluates the gridded station ID.
4. `station_id` is derived from lat/lon grid points.

## 5. Live Pipeline
**Trace**: Open-Meteo → `fetch_open_meteo()` → `/api/skyguard/live/{city}` → Physics Check → Stat Check → UI
- **Physics**: Hardcoded bounds (Temp: -20 to 60°C, Humidity: 0-100%, Pressure: 900-1100hPa).
- **Statistics**: Calculates the median and Mean Absolute Deviation (MAD) of the *entire* historical dataset for that station.
- **CRITICAL ISSUE**: The baseline is an all-time median. Comparing a live observation (e.g., a hot summer afternoon) against the all-time median (which includes winter nights) will erroneously flag normal diurnal/seasonal peaks as `ANOMALOUS`. The baseline is not time-aware.

## 6. Historical Pipeline
**Trace**: Precomputed CSVs → `/api/skyguard/history/{station}/{date}` → UI
- **Physics**: PRECOMPUTED (Read from `physics_status` in CSV).
- **Statistics**: PRECOMPUTED (Read from `stat_status` in CSV). Note: The API re-generates text evidence using the flawed all-time median, which could contradict the CSV's precomputed status.
- **Peer**: PRECOMPUTED (Read from `peer_status`).
- **Fusion**: PRECOMPUTED (Read from `fusion_status`).
- **Health**: PRECOMPUTED (Read from `station_health_score`).

## 7. Live ↔ Historical Relationship
Does the current live observation have meaningful historical context? **Barely.**
- **Same identity?** Loosely mapped via dictionary.
- **Same coordinates?** No (City center vs Grid point).
- **Same variable definitions?** No (Open-Meteo model data vs Historical gridded data).
- **Same baseline?** The live baseline uses the historical data, but aggregates it improperly (all-time median).
- You cannot seamlessly investigate a live anomaly historically because historical data ends in the past, and live trust data is disabled.

## 8. Historical Demo Case Provenance
The 5 demo cases in `/api/skyguard/cases` are **genuine historical examples selected from the precomputed pipeline**. They are not artificially assembled at runtime; they point to specific rows in the CSVs where the offline ML pipeline previously detected these exact conditions.

## 9. 30-Day Graph Provenance
- **Dataset**: `SKYGUARD_HEALTH_DF`
- **Station/Date**: Uses the selected demo case's `station_id` and `date_str`.
- **Range**: Exactly 30 days ending on the selected target date.
- **Plot**: Plots actual precomputed Phase 8 trust scores (`station_health_score`).
- **Live Mode**: The graph is empty/blank during live mode because there is no historical trust score context for the current Open-Meteo observation.

## 10. Recent Events Provenance
- **Dataset**: Merged `SKYGUARD_HEALTH_DF` and `SKYGUARD_FUSION_DF`.
- **Range**: Same 30-day window as the graph.
- **Display**: Sliced to the 7 most recent events from that window.
- **Conclusion**: The Recent Events, 30-Day Graph, and Trust Score all accurately describe the exact same station and time period.

## 11. Decision Logic
| Aspect | Live | Historical |
|---|---|---|
| Physics | Hardcoded bounds | Precomputed |
| Statistics | All-time median deviation | Precomputed |
| Peer | Unavailable | Precomputed |
| Fusion | Rule-based (Physics/Stat) | Precomputed |
| Trust | Unavailable | Precomputed |
| Decision rule| If dev > 3 -> ANOMALOUS | Precomputed |

**Contradiction Risk**: UI dynamically recalculates historical `stat_evidence` using all-time median/MAD. If the offline CSV generator used a rolling window, the API-generated text evidence ("deviates from baseline") might contradict the CSV's `stat_status`.

## 12. Decision Strength Logic
- **Live**: Hard-coded to "HIGH" (if Anomalous) or "MODERATE" (if Watch).
- **Historical**: Based on precomputed `fusion_confidence` metric. >= 80 is HIGH, >= 50 is MODERATE, else LOW.
- **Defensibility**: It is a heuristic weight, not a calibrated probability.

## 13. Root Cause Logic
- **Live**: Hard-coded mappings based strictly on which detector tripped (`PHYSICAL_IMPOSSIBILITY`, `STATISTICAL_DEVIATION`, `NORMAL_BEHAVIOUR`).
- **Historical**: Directly parsed from the `root_cause` column in the precomputed CSV.

## 14. Anomaly Report Audit
The Anomaly Report UI is highly effective for a hackathon judge. It clearly delineates detectors, provides evidence bullet points, and offers an explanation. 
**Missing**: Live mode entirely lacks Peer Consensus, and the "Expected Baseline" lacks time-of-day/seasonality context. 

## 15. Station Trust Audit
Station Trust is entirely powered by the historical dataset. Live observations do not update the trust score. The UI accurately reflects this by greying out the trust section and stating "Station trust is calculated from the historical Fusion + Health pipeline".

## 16. Data Lineage Diagrams

**A. LIVE**
Open-Meteo (REAL/MODEL) → `main.py` (DERIVED BASELINE) → UI

**B. HISTORICAL**
CSVs (PRECOMPUTED) → `main.py` (REAL LOOKUP) → UI

**C. TRUST & GRAPH**
CSVs (PRECOMPUTED) → `main.py` (REAL FILTER 30-DAYS) → UI

## 17. Performance Findings
- **Startup**: `pd.to_datetime` runs on the entire fusion dataset, which could slow down server startup.
- **Live Request**: Calculates `.median()` on a filtered Pandas DataFrame on *every* live request. While manageable for small datasets, this is extremely inefficient. Precomputing baseline medians at startup would be vastly superior.

## 18. UI/Demo Problems
1. **Misleading Baseline**: Using all-time median for live comparison (CRITICAL).
2. **Missing Peer Data**: Live mode clearly states peer data is missing, which is honest but weakens the live demo (NEEDS FIX).
3. **Data Source Identity**: Calling it "Automatic Weather Station" anomaly detection when using Open-Meteo API (CRITICAL).

## 19. Judge Red-Team Questions
1. **"Is this actual AWS telemetry?"**
   - *Code*: No, it's Open-Meteo and Gridded Historical Data.
   - *Risk*: Disqualification if claimed as real hardware data.
   - *Fix*: Frame it as "simulated AWS data using granular model/gridded data".
2. **"How does your baseline account for summer vs winter?"**
   - *Code*: It doesn't. It uses all-time median.
   - *Risk*: Complete loss of technical credibility.
   - *Fix*: Calculate median by month/hour.
3. **"Where does peer consensus come from in live mode?"**
   - *Code*: It doesn't exist.
   - *Risk*: Shows the live pipeline is incomplete.
   - *Fix*: Implement a spatial query to nearby Open-Meteo coordinates.

## 20. Claim/Terminology Audit
- **"AWS telemetry"**: MISLEADING. It is model/gridded data.
- **"Sensor fault"**: MISLEADING. Open-Meteo APIs don't have sensor faults.
- **"Real-time"**: SAFE (Near-real-time via API).

## 21. CRITICAL ISSUES (P0)
**P0-1: Flawed Live Baseline Calculation**
- *File*: `main.py`
- *Component*: `skyguard_live()`
- *Current Behaviour*: Computes all-time median for temp/humidity/pressure.
- *Problem*: Ignores seasonality and diurnal cycles, guaranteeing false positives.
- *Desired Behaviour*: Filter historical baseline by month and hour of day.
- *Risk of changing*: Low. Just requires modifying the pandas filter condition.

**P0-2: Contradictory Historical Evidence Generation**
- *File*: `main.py`
- *Component*: `skyguard_history()`
- *Current Behaviour*: Recalculates `stat_evidence` using all-time median.
- *Problem*: Can produce text that contradicts the precomputed `stat_status`.
- *Desired Behaviour*: Re-use the exact parameters that generated the CSV, or simply omit specific numeric deviations if they cannot be accurately reproduced.

## 22. IMPORTANT ISSUES (P1)
**P1-1: Live Peer Consensus Missing**
- *File*: `main.py`
- *Component*: `skyguard_live()`
- *Problem*: "Peer Consensus is unavailable".
- *Desired Behaviour*: Fetch Open-Meteo data for adjacent cities/coords to simulate a peer check.

## 23. NICE-TO-HAVE ISSUES (P2)
**P2-1: DataFrame Median Performance**
- Precalculate medians/MADs into a dictionary at startup rather than scanning the DataFrame on every live request.

## 24. Recommended Reconstruction
1. **P0**: Update Pandas filters in `main.py` to match current month/hour.
2. **P0**: Fix documentation/UI claims to state "Simulated AWS Telemetry using Gridded Data".
3. **P1**: Add 2-3 extra Open-Meteo calls in `fetch_open_meteo` to generate a live peer consensus.

---
**AUDIT COMPLETE**
FILES INSPECTED: 4
ENDPOINTS INSPECTED: 7
DATA SOURCES IDENTIFIED: 4
CRITICAL ISSUES: 2
IMPORTANT ISSUES: 1
