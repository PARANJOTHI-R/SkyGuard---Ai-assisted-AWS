from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import pandas as pd
from contextlib import asynccontextmanager
import math

SKYGUARD_FUSION_DF = None
SKYGUARD_HEALTH_DF = None
SKYGUARD_NORM_DF = None
LOCATIONS_DF = None
SKYGUARD_CITY_MAP = {
    "tiruppur": "TN_11.159999_77.4",
    "coimbatore": "TN_11.039999_76.92",
    "chennai": "TN_13.079999_80.28",
    "madurai": "TN_9.959999_78.12",
    "salem": "TN_11.639999_78.12",
    "erode": "TN_11.399999_77.76",
    "trichy": "TN_10.799999_78.72",
    "tirunelveli": "TN_8.759999_77.76",
    "thoothukudi": "TN_8.759999_78.12",
}

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
REPO_ROOT = BASE_DIR.parent.parent
SKYGUARD_DIR = REPO_ROOT / "skyguard"


def _load_dataset(csv_path: Path, columns: list[str]) -> pd.DataFrame | None:
    """Load dataset from CSV if present, otherwise from lossless Parquet."""
    parquet_path = csv_path.with_suffix(".parquet")
    if csv_path.exists():
        return pd.read_csv(csv_path, usecols=columns)
    if parquet_path.exists():
        return pd.read_parquet(parquet_path, columns=columns)
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global SKYGUARD_FUSION_DF, SKYGUARD_HEALTH_DF, SKYGUARD_NORM_DF, LOCATIONS_DF
    # Load historical datasets for review demo (relative to repository root)
    data_dir = SKYGUARD_DIR / "data"
    fusion_path = data_dir / "fusion" / "tamilnadu_2024_fusion.csv"
    health_path = data_dir / "health" / "tamilnadu_2024_health.csv"
    norm_path = data_dir / "normalized" / "tamilnadu_2024_normalized.csv"
    loc_path = data_dir / "metadata" / "locations.csv"

    SKYGUARD_FUSION_DF = _load_dataset(
        fusion_path,
        ['station_id', 'timestamp', 'fusion_status', 'fusion_confidence', 'root_cause',
         'physics_status', 'stat_status', 'peer_status',
         'physics_score', 'stat_score', 'peer_score',
         'fusion_evidence', 'fusion_explanation'],
    )
    SKYGUARD_HEALTH_DF = _load_dataset(
        health_path,
        ['station_id', 'timestamp', 'fusion_status', 'root_cause', 'station_health_score', 'station_health_status', 'health_explanation'],
    )
    SKYGUARD_NORM_DF = _load_dataset(
        norm_path,
        ['station_id', 'timestamp', 'temperature_c', 'humidity_pct', 'pressure_hpa'],
    )

    if SKYGUARD_FUSION_DF is not None and SKYGUARD_HEALTH_DF is not None and SKYGUARD_NORM_DF is not None:
        if loc_path.exists():
            LOCATIONS_DF = pd.read_csv(loc_path)

        # Convert timestamp to datetime for easier sorting/filtering
        SKYGUARD_FUSION_DF['timestamp'] = pd.to_datetime(SKYGUARD_FUSION_DF['timestamp'])
        SKYGUARD_HEALTH_DF['timestamp'] = pd.to_datetime(SKYGUARD_HEALTH_DF['timestamp'])
        SKYGUARD_NORM_DF['timestamp'] = pd.to_datetime(SKYGUARD_NORM_DF['timestamp'])
    else:
        SKYGUARD_FUSION_DF = None
        SKYGUARD_HEALTH_DF = None
        SKYGUARD_NORM_DF = None

    yield
    # Cleanup
    SKYGUARD_FUSION_DF = None
    SKYGUARD_HEALTH_DF = None
    SKYGUARD_NORM_DF = None
    LOCATIONS_DF = None

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad
    a = math.sin(dlat / 2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

app = FastAPI(title="Tamil Nadu Weather API", lifespan=lifespan)

# Coordinates mapped explicitly to historical grid points.
CITIES = {
    "tiruppur": {"name": "Tiruppur", "latitude": 11.159999, "longitude": 77.4},
    "coimbatore": {"name": "Coimbatore", "latitude": 11.039999, "longitude": 76.92},
    "chennai": {"name": "Chennai", "latitude": 13.079999, "longitude": 80.28},
    "madurai": {"name": "Madurai", "latitude": 9.959999, "longitude": 78.12},
    "salem": {"name": "Salem", "latitude": 11.639999, "longitude": 78.12},
    "erode": {"name": "Erode", "latitude": 11.399999, "longitude": 77.76},
    "trichy": {"name": "Tiruchirappalli", "latitude": 10.799999, "longitude": 78.72},
    "tirunelveli": {"name": "Tirunelveli", "latitude": 8.759999, "longitude": 77.76},
    "thoothukudi": {"name": "Thoothukudi", "latitude": 8.759999, "longitude": 78.12},
    "vellore": {"name": "Vellore", "latitude": 12.959999, "longitude": 79.08},
}

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

# Simple in-memory cache:
# city -> {"expires": datetime, "data": dict}
CACHE: Dict[str, Dict[str, Any]] = {}
CACHE_SECONDS = 300  # 5 minutes


async def fetch_open_meteo(city_key: str) -> dict:
    city = CITIES[city_key]

    params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "current": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "apparent_temperature",
            "precipitation",
            "rain",
            "weather_code",
            "wind_speed_10m",
            "wind_direction_10m",
            "wind_gusts_10m",
            "surface_pressure",
        ]),
        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation_probability",
            "precipitation",
            "rain",
            "weather_code",
            "wind_speed_10m",
        ]),
        "forecast_days": 3,
        "timezone": "Asia/Kolkata",
    }

    timeout = httpx.Timeout(15.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(OPEN_METEO_URL, params=params)
        response.raise_for_status()
        raw = response.json()

    return {
        "success": True,
        "source": "Open-Meteo",
        "source_url": OPEN_METEO_URL,
        "location": city,
        "timezone": raw.get("timezone"),
        "current": raw.get("current"),
        "hourly": raw.get("hourly"),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "cache_seconds": CACHE_SECONDS,
        "frontend_refresh_seconds": 600,
        "note": (
            "Near-real-time weather. The application refreshes every 10 minutes, "
            "but upstream weather-model updates occur on their own schedules."
        ),
    }

async def fetch_open_meteo_batch(lats: list, lons: list) -> dict:
    params = {
        "latitude": ",".join(map(str, lats)),
        "longitude": ",".join(map(str, lons)),
        "current": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "surface_pressure",
        ]),
        "timezone": "Asia/Kolkata",
    }
    timeout = httpx.Timeout(15.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(OPEN_METEO_URL, params=params)
        response.raise_for_status()
        raw = response.json()
    return raw


@app.get("/api/health")
async def health():
    return {"success": True, "service": "Tamil Nadu Weather API"}


@app.get("/api/cities")
async def cities():
    return {"success": True, "cities": CITIES}


@app.get("/api/weather/{city_key}")
async def weather(city_key: str):
    city_key = city_key.lower().strip()

    if city_key not in CITIES:
        raise HTTPException(
            status_code=404,
            detail=f"City '{city_key}' is not supported. Use /api/cities."
        )

    now = datetime.now(timezone.utc)
    cached = CACHE.get(city_key)

    if cached and cached["expires"] > now:
        result = dict(cached["data"])
        result["served_from_cache"] = True
        return result

    try:
        data = await fetch_open_meteo(city_key)
    except httpx.HTTPError as exc:
        # If upstream is temporarily unavailable, return still-valid cache.
        if cached:
            result = dict(cached["data"])
            result["served_from_cache"] = True
            result["upstream_warning"] = str(exc)
            return result

        raise HTTPException(
            status_code=502,
            detail=f"Unable to fetch weather from Open-Meteo: {exc}"
        )

    CACHE[city_key] = {
        "data": data,
        "expires": now.timestamp() and datetime.fromtimestamp(
            now.timestamp() + CACHE_SECONDS, tz=timezone.utc
        ),
    }

    data["served_from_cache"] = False
    return data


@app.get("/api/skyguard/mapping")
async def skyguard_mapping():
    return {"success": True, "mapping": SKYGUARD_CITY_MAP}

@app.get("/api/skyguard/cases")
async def skyguard_cases():
    return {
        "success": True,
        "cases": [
            {
                "id": "case_normal",
                "label": "Erode: Healthy Station (Normal)",
                "station_id": "TN_11.399999_77.76",
                "date": "2024-07-02"
            },
            {
                "id": "case_stat",
                "label": "Erode: Isolated Spike (Multi-Layer Anomaly)",
                "station_id": "TN_11.399999_77.76",
                "date": "2024-07-01"
            },
            {
                "id": "case_regional",
                "label": "Erode: Regional Weather Event",
                "station_id": "TN_11.399999_77.76",
                "date": "2024-07-28"
            },
            {
                "id": "case_frozen",
                "label": "Erode: Frozen Sensor/Drift",
                "station_id": "TN_11.399999_77.76",
                "date": "2024-07-11"
            }
        ]
    }

@app.get("/api/skyguard/live/{city_key}")
async def skyguard_live(city_key: str):
    if SKYGUARD_NORM_DF is None or LOCATIONS_DF is None:
        raise HTTPException(status_code=503, detail="SkyGuard historical baseline not loaded.")
        
    city_key = city_key.lower().strip()
    if city_key not in SKYGUARD_CITY_MAP:
        raise HTTPException(status_code=404, detail=f"No SkyGuard mapping for city '{city_key}'")
        
    station_id = SKYGUARD_CITY_MAP[city_key]
    
    # Fetch live weather (reuses existing logic and cache)
    now = datetime.now(timezone.utc)
    cached = CACHE.get(city_key)
    
    if cached and cached["expires"] > now:
        weather_data = dict(cached["data"])
    else:
        try:
            weather_data = await fetch_open_meteo(city_key)
            CACHE[city_key] = {
                "data": weather_data,
                "expires": now.timestamp() and datetime.fromtimestamp(now.timestamp() + CACHE_SECONDS, tz=timezone.utc),
            }
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Unable to fetch live weather: {e}")

    current = weather_data.get("current", {})
    live_temp = current.get("temperature_2m")
    live_hum = current.get("relative_humidity_2m")
    live_pres = current.get("surface_pressure")
    
    if live_temp is None or live_hum is None or live_pres is None:
        raise HTTPException(status_code=400, detail="Incomplete live weather data.")
        
    # Get baseline from history - MONTHLY
    history = SKYGUARD_NORM_DF[SKYGUARD_NORM_DF['station_id'] == station_id]
    if history.empty:
        raise HTTPException(status_code=404, detail="Insufficient historical context for this location.")
        
    current_month = now.month
    monthly_history = history[history['timestamp'].dt.month == current_month]
    
    if len(monthly_history) >= 10:
        base_df = monthly_history
        baseline_type = f"Monthly Median (Month {current_month})"
    else:
        base_df = history
        baseline_type = "Annual Median (Fallback)"
        
    med_t = base_df['temperature_c'].median()
    mad_t = (base_df['temperature_c'] - med_t).abs().median() or 1.0
    
    med_h = base_df['humidity_pct'].median()
    mad_h = (base_df['humidity_pct'] - med_h).abs().median() or 5.0
    
    med_p = base_df['pressure_hpa'].median()
    mad_p = (base_df['pressure_hpa'] - med_p).abs().median() or 2.0
    
    # Physics Check
    physics_status = "NORMAL"
    physics_evidence = []
    if live_hum < 0 or live_hum > 100:
        physics_status = "ANOMALOUS"
        physics_evidence.append(f"⚠ Humidity {live_hum}% is outside physical bounds 0-100%.")
    if live_temp < -20 or live_temp > 60:
        physics_status = "ANOMALOUS"
        physics_evidence.append(f"⚠ Temperature {live_temp}°C is outside plausible bounds.")
    if live_pres < 900 or live_pres > 1100:
        physics_status = "ANOMALOUS"
        physics_evidence.append(f"⚠ Pressure {live_pres}hPa is outside plausible bounds.")
        
    if physics_status == "NORMAL":
        physics_evidence.append("✓ All values within physically plausible limits.")
        
    # Stat Check
    stat_status = "NORMAL"
    stat_evidence = []
    
    dev_t = abs(live_temp - med_t) / mad_t
    dev_h = abs(live_hum - med_h) / mad_h
    dev_p = abs(live_pres - med_p) / mad_p
    
    if dev_t > 3 or dev_h > 3 or dev_p > 3:
        stat_status = "ANOMALOUS"
    elif dev_t > 2 or dev_h > 2 or dev_p > 2:
        stat_status = "WATCH"
        
    if dev_t > 2:
        stat_evidence.append(f"⚠ Temperature {live_temp}°C deviates from {baseline_type} {med_t:.1f}°C ± {mad_t:.1f}°C.")
    else:
        stat_evidence.append(f"✓ Temperature {live_temp}°C is within {baseline_type} {med_t:.1f}°C ± {mad_t:.1f}°C.")
    
    if dev_h > 2:
        stat_evidence.append(f"⚠ Humidity {live_hum}% deviates from {baseline_type} {med_h:.0f}% ± {mad_h:.0f}%.")
    else:
        stat_evidence.append(f"✓ Humidity {live_hum}% is within {baseline_type} {med_h:.0f}% ± {mad_h:.0f}%.")
        
    # Peer Consensus
    peer_status = "UNKNOWN"
    peer_evidence = []
    peer_cache_key = f"{city_key}_peers"
    cached_peers = CACHE.get(peer_cache_key)
    
    peer_data = None
    if cached_peers and cached_peers["expires"] > now:
        peer_data = cached_peers["data"]
        peers_found = cached_peers.get("peers_found", [])
    else:
        # Calculate Haversine neighbors
        city_lat = CITIES[city_key]["latitude"]
        city_lon = CITIES[city_key]["longitude"]
        
        def dist(row):
            return haversine(city_lat, city_lon, row['latitude'], row['longitude'])
            
        distances = LOCATIONS_DF.apply(dist, axis=1)
        neighbors = LOCATIONS_DF[(distances <= 20.0) & (LOCATIONS_DF['station_id'] != station_id)]
        peers_found = neighbors['station_id'].tolist()
        
        if len(neighbors) >= 3:
            try:
                peer_data = await fetch_open_meteo_batch(neighbors['latitude'].tolist(), neighbors['longitude'].tolist())
                CACHE[peer_cache_key] = {
                    "data": peer_data,
                    "peers_found": peers_found,
                    "expires": now.timestamp() and datetime.fromtimestamp(now.timestamp() + CACHE_SECONDS, tz=timezone.utc),
                }
            except Exception as e:
                peer_evidence.append(f"⚠ Failed to fetch peer data: {e}")
                peer_data = None
        else:
            peer_evidence.append(f"⚠ Insufficient peers in 20km radius ({len(neighbors)} found). Minimum 3 required.")
            
    if peer_data and len(peers_found) >= 3:
        try:
            # Handle Open-Meteo batch response format (list of dicts)
            peer_temps = [p.get("current", {}).get("temperature_2m") for p in peer_data] if isinstance(peer_data, list) else []
            peer_hums = [p.get("current", {}).get("relative_humidity_2m") for p in peer_data] if isinstance(peer_data, list) else []
            peer_press = [p.get("current", {}).get("surface_pressure") for p in peer_data] if isinstance(peer_data, list) else []
            
            # Filter None values
            peer_temps = [v for v in peer_temps if v is not None]
            peer_hums = [v for v in peer_hums if v is not None]
            peer_press = [v for v in peer_press if v is not None]
            
            if len(peer_temps) >= 3 and len(peer_hums) >= 3 and len(peer_press) >= 3:
                p_med_t = pd.Series(peer_temps).median()
                p_mad_t = (pd.Series(peer_temps) - p_med_t).abs().median() or 1.0
                
                p_med_h = pd.Series(peer_hums).median()
                p_mad_h = (pd.Series(peer_hums) - p_med_h).abs().median() or 5.0
                
                p_med_p = pd.Series(peer_press).median()
                p_mad_p = (pd.Series(peer_press) - p_med_p).abs().median() or 2.0
                
                peer_dev_t = abs(live_temp - p_med_t) / p_mad_t
                peer_dev_h = abs(live_hum - p_med_h) / p_mad_h
                peer_dev_p = abs(live_pres - p_med_p) / p_mad_p
                
                if peer_dev_t > 3 or peer_dev_h > 3 or peer_dev_p > 3:
                    peer_status = "ANOMALOUS"
                    peer_evidence.append(f"⚠ Observation deviates significantly from {len(peer_temps)} geographical peers.")
                else:
                    peer_status = "NORMAL"
                    peer_evidence.append(f"✓ Observation is spatially consistent with {len(peer_temps)} geographical peers.")
            else:
                peer_evidence.append("⚠ Incomplete peer data received from Open-Meteo.")
        except Exception as e:
            peer_evidence.append(f"⚠ Error calculating peer consensus: {str(e)}")

    # Fusion
    fusion_explanation = ""
    if physics_status == "ANOMALOUS":
        fusion_status = "ANOMALOUS"
        root_cause = "PHYSICAL_IMPOSSIBILITY"
        decision_strength = "HIGH"
        fusion_explanation = "Observation violates physical bounds. Classified as a data-quality anomaly."
    elif stat_status == "ANOMALOUS" and peer_status == "NORMAL":
        fusion_status = "ANOMALOUS"
        root_cause = "ISOLATED_STATION_ANOMALY"
        decision_strength = "HIGH"
        fusion_explanation = "Observation shows extreme statistical deviation, but peers are normal. Likely an isolated sensor failure."
    elif stat_status == "ANOMALOUS" and peer_status == "ANOMALOUS":
        fusion_status = "WATCH"
        root_cause = "REGIONAL_WEATHER_EVENT"
        decision_strength = "MODERATE"
        fusion_explanation = "Both the station and its peers are reporting extreme values. This is likely a regional weather event rather than a sensor fault. Trust is preserved."
    elif stat_status == "WATCH":
        fusion_status = "WATCH"
        root_cause = "HISTORICAL_DEVIATION"
        decision_strength = "LOW"
        fusion_explanation = "Observation shows moderate unusual behaviour relative to this station's historical pattern."
    elif stat_status == "NORMAL" and peer_status == "ANOMALOUS":
        fusion_status = "WATCH"
        root_cause = "SPATIAL_INCONSISTENCY"
        decision_strength = "MODERATE"
        fusion_explanation = "Station is normal historically, but peers are diverging significantly. This creates spatial inconsistency."
    else:
        fusion_status = "NORMAL"
        root_cause = "NORMAL_BEHAVIOUR"
        decision_strength = "HIGH"
        fusion_explanation = "Observation is physically plausible, matches baseline, and aligns with peers."
        
    if peer_status == "UNKNOWN" and fusion_status != "ANOMALOUS":
        decision_strength = "MODERATE"
        fusion_explanation += " (Evidence degraded due to unavailable peer consensus)."
        
    fusion_evidence = physics_evidence + stat_evidence + peer_evidence
        
    return {
        "success": True,
        "station_id": station_id,
        "coordinate": {"latitude": CITIES[city_key]["latitude"], "longitude": CITIES[city_key]["longitude"]},
        "date": "LIVE",
        "source": "Open-Meteo",
        "observation": {
            "temperature_c": live_temp,
            "humidity_pct": live_hum,
            "pressure_hpa": live_pres,
            "timestamp": weather_data.get("fetched_at_utc")
        },
        "expected_context": {
            "baseline_type": baseline_type
        },
        "detectors": {
            "physics": {
                "status": physics_status,
                "evidence": physics_evidence
            },
            "statistical": {
                "status": stat_status,
                "evidence": stat_evidence
            },
            "peer": {
                "status": peer_status,
                "peer_count": len(peers_found) if peer_data else 0,
                "evidence": peer_evidence
            }
        },
        "fusion": {
            "status": fusion_status,
            "root_cause": root_cause,
            "explanation": fusion_explanation,
            "evidence": fusion_evidence,
            "confidence": decision_strength
        },
        "health": {
            "score": None,
            "status": "UNKNOWN",
            "explanation": "Station trust is calculated from the historical Fusion + Health pipeline and is not updated from this live-only evaluation.",
            "history": []
        }
    }


@app.get("/api/skyguard/history/{station_id}/{date_str}")
async def skyguard_history(station_id: str, date_str: str):
    if SKYGUARD_FUSION_DF is None or SKYGUARD_HEALTH_DF is None or SKYGUARD_NORM_DF is None:
        raise HTTPException(status_code=503, detail="SkyGuard historical data not loaded.")
        
    try:
        target_date = pd.to_datetime(date_str)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.")
        
    # Check if this is a Phase 10 demo request (Erode in July 2024)
    is_phase10 = False
    f_df, h_df, n_df = SKYGUARD_FUSION_DF, SKYGUARD_HEALTH_DF, SKYGUARD_NORM_DF
    if station_id == "TN_11.399999_77.76" and target_date.month == 7 and target_date.year == 2024:
        # Load Phase 10 Erode data dynamically if it exists
        try:
            p10_dir = SKYGUARD_DIR / "phase10" / "results"
            p10_f = pd.read_csv(p10_dir / "phase10_fusion_erode.csv")
            p10_h = pd.read_csv(p10_dir / "phase10_health_erode.csv")
            p10_n = pd.read_csv(p10_dir / "phase10_normalized_erode.csv")
            
            p10_f['timestamp'] = pd.to_datetime(p10_f['timestamp'])
            p10_h['timestamp'] = pd.to_datetime(p10_h['timestamp'])
            p10_n['timestamp'] = pd.to_datetime(p10_n['timestamp'])
            
            f_df = pd.concat([f_df[f_df['station_id'] != station_id], p10_f])
            h_df = pd.concat([h_df[h_df['station_id'] != station_id], p10_h])
            n_df = pd.concat([n_df[n_df['station_id'] != station_id], p10_n])
            is_phase10 = True
        except Exception as e:
            pass
            
    # Get the specific observation
    fusion_row = f_df[(f_df['station_id'] == station_id) & (f_df['timestamp'] == target_date)]
    health_row = h_df[(h_df['station_id'] == station_id) & (h_df['timestamp'] == target_date)]
    norm_row = n_df[(n_df['station_id'] == station_id) & (n_df['timestamp'] == target_date)]
    
    if fusion_row.empty or health_row.empty or norm_row.empty:
        raise HTTPException(status_code=404, detail="Observation not found in historical data.")
        
    fusion_data = fusion_row.iloc[0].to_dict()
    health_data = health_row.iloc[0].to_dict()
    norm_data = norm_row.iloc[0].to_dict()
    
    # Get recent 30 days of health history for the chart
    end_date = target_date
    start_date = end_date - pd.Timedelta(days=30)
    
    history_df = h_df[
        (h_df['station_id'] == station_id) & 
        (h_df['timestamp'] > start_date) & 
        (h_df['timestamp'] <= end_date)
    ].sort_values('timestamp')
    
    history_merged = history_df.copy()
    history_merged['timestamp_str'] = history_merged['timestamp'].dt.strftime('%Y-%m-%d')
    
    # Format NaN to None for JSON
    fusion_data = {k: (None if pd.isna(v) else v) for k, v in fusion_data.items()}
    health_data = {k: (None if pd.isna(v) else v) for k, v in health_data.items()}
    norm_data = {k: (None if pd.isna(v) else v) for k, v in norm_data.items()}
    
    history_records = history_merged[['timestamp_str', 'fusion_status', 'root_cause', 'station_health_score']].to_dict(orient='records')
    
    # Calculate some stats
    recent_anomalies = len(history_merged[history_merged['fusion_status'] == 'ANOMALOUS'])
    recent_watches = len(history_merged[history_merged['fusion_status'] == 'WATCH'])
    
    # Count consecutive anomalies ending on target date
    consecutive = 0
    for status in reversed(history_merged['fusion_status'].tolist()):
        if status in ['ANOMALOUS', 'WATCH']:
            consecutive += 1
        elif status == 'NORMAL':
            break
            
    # Clean fusion evidence (precomputed only, DO NOT RECALCULATE)
    physics_status_val = fusion_data.get('physics_status', 'NORMAL')
    stat_status_val = fusion_data.get('stat_status', 'NORMAL')
    peer_status_val = fusion_data.get('peer_status', 'NORMAL')
    
    # Generate Physics Evidence
    physics_explanation = fusion_data.get('physics_explanation')
    if pd.notna(physics_explanation) and physics_explanation:
        physics_evidence = [physics_explanation]
    else:
        if physics_status_val == 'NORMAL':
            physics_evidence = ["✓ Physical metrics within plausible bounds."]
        else:
            physics_evidence = ["⚠ Physically implausible observation detected."]
            
    # Generate Stat Evidence
    stat_explanation = fusion_data.get('stat_explanation')
    if pd.notna(stat_explanation) and stat_explanation:
        stat_evidence = [stat_explanation]
    else:
        z_score = fusion_data.get('stat_temperature_zscore')
        z_str = f" (Z-Score: {z_score:.1f})" if pd.notna(z_score) else ""
        if stat_status_val == 'NORMAL':
            stat_evidence = [f"✓ Observation is consistent with historical baseline{z_str}."]
        else:
            stat_evidence = [f"⚠ Observation deviates significantly from historical baseline{z_str}."]
            
    # Generate Peer Evidence
    peer_explanation = fusion_data.get('peer_explanation')
    if pd.notna(peer_explanation) and peer_explanation:
        peer_evidence = [peer_explanation]
    else:
        peer_z = fusion_data.get('peer_temperature_zscore')
        peer_z_str = f" (Deviation Z-Score: {peer_z:.1f})" if pd.notna(peer_z) else ""
        if peer_status_val == 'NORMAL':
            peer_evidence = [f"✓ Geographic peers agree with observation{peer_z_str}."]
        else:
            peer_evidence = [f"⚠ Station diverges significantly from its peers. Peers remain NORMAL{peer_z_str}."]
            
    # Decision Strength Logic
    numeric_conf = fusion_data.get('fusion_confidence', 0.0)
    fusion_status_val = fusion_data.get('fusion_status', 'NORMAL')
    
    if fusion_status_val == 'NORMAL':
        # For NORMAL, lower anomaly confidence means HIGH decision strength
        if numeric_conf <= 0.3:
            qual_conf = "HIGH"
        elif numeric_conf <= 0.6:
            qual_conf = "MODERATE"
        else:
            qual_conf = "LOW"
    else:
        # For ANOMALOUS/WATCH, higher anomaly confidence means HIGH decision strength
        if numeric_conf >= 0.8:
            qual_conf = "HIGH"
        elif numeric_conf >= 0.5:
            qual_conf = "MODERATE"
        else:
            qual_conf = "LOW"
            
    return {
        "success": True,
        "station_id": station_id,
        "date": date_str,
        "source": "Historical Dataset (Controlled regional-event evaluation)" if is_phase10 else "Historical Dataset",
        "observation": {
            "temperature_c": norm_data.get('temperature_c'),
            "humidity_pct": norm_data.get('humidity_pct'),
            "pressure_hpa": norm_data.get('pressure_hpa'),
            "timestamp": date_str + "T00:00:00Z"
        },
        "expected_context": {
            "baseline_type": "Precomputed (Phase 5/7/8)"
        },
        "detectors": {
            "physics": {
                "status": fusion_data.get('physics_status'),
                "evidence": physics_evidence
            },
            "statistical": {
                "status": fusion_data.get('stat_status'),
                "evidence": stat_evidence
            },
            "peer": {
                "status": fusion_data.get('peer_status'),
                "peer_count": None,
                "evidence": peer_evidence
            }
        },
        "fusion": {
            "status": fusion_data.get('fusion_status'),
            "root_cause": fusion_data.get('root_cause'),
            "explanation": fusion_data.get('fusion_explanation'),
            "evidence": [fusion_data.get('fusion_evidence')] if pd.notna(fusion_data.get('fusion_evidence')) else [],
            "confidence": qual_conf
        },
        "health": {
            "score": health_data.get('station_health_score'),
            "status": health_data.get('station_health_status'),
            "explanation": health_data.get('health_explanation'),
            "recent_anomalies": recent_anomalies,
            "recent_watches": recent_watches,
            "consecutive_anomalies": consecutive,
            "history": history_records
        }
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def home():
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
