"""
SkyGuard AI -- Phase 8: Station Health / Trust Score
======================================================
Evaluates the chronological health of each station based on its recent
fused anomaly history.

INPUTS:
  data/fusion/tamilnadu_{year}_fusion.csv

OUTPUTS:
  data/health/tamilnadu_{year}_health.csv
  data/metadata/health_rules.json
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT   = Path(__file__).resolve().parent.parent
FUSION_DIR     = PROJECT_ROOT / "data" / "fusion"
HEALTH_DIR     = PROJECT_ROOT / "data" / "health"
META_DIR       = PROJECT_ROOT / "data" / "metadata"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HEALTH_CONFIG = {
    "model": {
        "initial_health": 100.0,
        "max_health": 100.0,
        "min_health": 0.0,
        "health_window_days": 14,
        "recovery_rate_per_normal_day": 7.5,
        "rationale": "Score is bounded 0-100. A normal observation recovers 7.5 points, meaning it takes ~14 consecutive normal days to fully recover from 0 to 100."
    },
    "penalties": {
        "PHYSICAL_IMPOSSIBILITY": 20.0,
        "MULTI_LAYER_ANOMALY": 15.0,
        "STATISTICAL_DEVIATION": 10.0,
        "SPATIAL_INCONSISTENCY": 10.0,
        "REGIONAL_WEATHER_EVENT": 0.0,
        "NORMAL": 0.0,
        "WATCH_STATUS": 2.0,
        "INSUFFICIENT_EVIDENCE": 0.0
    },
    "persistence": {
        "consecutive_multiplier_step": 0.2,
        "recent_anomaly_multiplier_step": 0.1,
        "rationale": "If anomalies occur consecutively, the penalty increases by 20% each time. Every anomaly in the trailing 14-day window adds a 10% multiplier to new penalties."
    },
    "thresholds": {
        "HEALTHY_MIN": 80.0,
        "DEGRADED_MIN": 40.0,
        "UNTRUSTED_MAX": 39.99
    }
}

# ---------------------------------------------------------------------------
# Core Chronological Engine
# ---------------------------------------------------------------------------
def calculate_station_health(station_df: pd.DataFrame) -> pd.DataFrame:
    """
    Chronologically processes a single station's fusion history to generate health.
    Expects station_df to be sorted by timestamp.
    """
    n_obs = len(station_df)
    
    health_scores = np.zeros(n_obs, dtype=float)
    health_status = np.full(n_obs, "INSUFFICIENT_HISTORY", dtype=object)
    penalties = np.zeros(n_obs, dtype=float)
    recoveries = np.zeros(n_obs, dtype=float)
    
    consec_anom_counts = np.zeros(n_obs, dtype=int)
    recent_anom_counts = np.zeros(n_obs, dtype=int)
    recent_watch_counts = np.zeros(n_obs, dtype=int)
    
    explanations = np.full(n_obs, "", dtype=object)
    
    # State tracking
    current_health = HEALTH_CONFIG["model"]["initial_health"]
    consecutive_anomalies = 0
    recent_window_events = [] # stores (is_anom, is_watch)
    
    window_size = HEALTH_CONFIG["model"]["health_window_days"]
    cfg_pen = HEALTH_CONFIG["penalties"]
    cfg_pers = HEALTH_CONFIG["persistence"]
    cfg_thr = HEALTH_CONFIG["thresholds"]
    rec_rate = HEALTH_CONFIG["model"]["recovery_rate_per_normal_day"]
    
    status_vals = station_df["fusion_status"].values
    cause_vals = station_df["root_cause"].values
    
    for i in range(n_obs):
        st = status_vals[i]
        cause = cause_vals[i]
        
        # Update trailing window
        is_anom = int(st == "ANOMALOUS")
        is_watch = int(st == "WATCH")
        
        recent_window_events.append((is_anom, is_watch))
        if len(recent_window_events) > window_size:
            recent_window_events.pop(0)
            
        recent_anom = sum(x[0] for x in recent_window_events)
        recent_watch = sum(x[1] for x in recent_window_events)
        
        recent_anom_counts[i] = recent_anom
        recent_watch_counts[i] = recent_watch
        
        penalty_applied = 0.0
        recovery_applied = 0.0
        exp = ""
        
        # Determine penalty and sequence
        if st == "ANOMALOUS":
            consecutive_anomalies += 1
            
            # Base penalty from root cause
            base_pen = cfg_pen.get(cause, 10.0)
            
            # Multiplier based on persistence
            # -1 on consec because the current one is included
            # -1 on recent because the current one is included
            mult = 1.0 + (cfg_pers["consecutive_multiplier_step"] * max(0, consecutive_anomalies - 1)) \
                       + (cfg_pers["recent_anomaly_multiplier_step"] * max(0, recent_anom - 1))
                       
            penalty_applied = base_pen * mult
            current_health -= penalty_applied
            
            if cause == "PHYSICAL_IMPOSSIBILITY":
                exp = "Physical violations caused a significant reduction in recent station trust."
            elif cause == "MULTI_LAYER_ANOMALY":
                exp = "Health reduced due to repeated multi-layer anomalies."
            elif cause == "SPATIAL_INCONSISTENCY":
                exp = "Health reduced due to spatial inconsistencies compared with local peers."
            else:
                exp = "Health reduced due to anomalous data behaviour."
                
        elif st == "WATCH" and cause != "REGIONAL_WEATHER_EVENT":
            consecutive_anomalies = max(0, consecutive_anomalies - 1)
            penalty_applied = cfg_pen["WATCH_STATUS"]
            current_health -= penalty_applied
            exp = "Minor health reduction due to watch-level baseline deviations."
            
        elif cause == "REGIONAL_WEATHER_EVENT":
            # Regional events don't penalize significantly and break consecutive fault chains
            consecutive_anomalies = 0
            penalty_applied = cfg_pen["REGIONAL_WEATHER_EVENT"]
            current_health -= penalty_applied
            exp = "Regional weather events were observed but did not reduce station health."
            
        elif st == "NORMAL":
            consecutive_anomalies = 0
            # Apply recovery
            if current_health < 100.0:
                recovery_applied = min(rec_rate, 100.0 - current_health)
                current_health += recovery_applied
                if current_health >= 100.0:
                    exp = "Station fully recovered after a sustained period of normal observations."
                else:
                    exp = "Station health recovering due to normal behaviour."
            else:
                exp = "Healthy: station has remained consistent across recent observations."
                
        elif st == "INSUFFICIENT_EVIDENCE":
            consecutive_anomalies = 0
            # No penalty, no recovery
            exp = "Insufficient evidence; health state frozen."
            
        # Clamp bounds
        current_health = max(0.0, min(100.0, current_health))
        
        # Record state
        health_scores[i] = current_health
        consec_anom_counts[i] = consecutive_anomalies
        penalties[i] = penalty_applied
        recoveries[i] = recovery_applied
        explanations[i] = exp
        
        # Determine status
        # If we have less than window_size observations, we can still assign a status, 
        # but if it's the very beginning we could say INSUFFICIENT_HISTORY.
        # Let's say first 3 obs are INSUFFICIENT_HISTORY unless health drops.
        if i < 3 and current_health >= cfg_thr["HEALTHY_MIN"]:
            health_status[i] = "INSUFFICIENT_HISTORY"
            explanations[i] = "Insufficient history to establish reliable station health."
        else:
            if current_health >= cfg_thr["HEALTHY_MIN"]:
                health_status[i] = "HEALTHY"
            elif current_health >= cfg_thr["DEGRADED_MIN"]:
                health_status[i] = "DEGRADED"
                if not exp.startswith("Health reduced"):
                    explanations[i] = "Station is in a degraded trust state due to recent history."
            else:
                health_status[i] = "UNTRUSTED"
                if not exp.startswith("Health reduced"):
                    explanations[i] = "Station is currently untrusted due to persistent anomalous behaviour."

    out = station_df[["station_id", "timestamp", "latitude", "longitude", "fusion_status", "root_cause"]].copy()
    out["station_health_score"] = np.round(health_scores, 2)
    out["station_health_status"] = health_status
    out["health_penalty"] = np.round(penalties, 2)
    out["health_recovery"] = np.round(recoveries, 2)
    out["recent_anomaly_count"] = recent_anom_counts
    out["recent_watch_count"] = recent_watch_counts
    out["consecutive_anomaly_count"] = consec_anom_counts
    out["health_explanation"] = explanations
    
    return out

# ---------------------------------------------------------------------------
# File I/O and Year Processing
# ---------------------------------------------------------------------------
def process_year(year: int, prior_state_df: pd.DataFrame = None) -> tuple[pd.DataFrame, dict]:
    print(f"\n  Processing {year} data ...")
    
    in_path = FUSION_DIR / f"tamilnadu_{year}_fusion.csv"
    df = pd.read_csv(in_path, low_memory=False)
    
    # Sort chronologically to ensure strict temporal evaluation
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["station_id", "timestamp"])
    
    # If we have prior state (e.g. from 2023), we would theoretically prepend it.
    # To keep processing isolated by year as requested (but maintaining station history if joined),
    # we can process all data at once if we want to cross year boundaries.
    # The prompt says "Run across 2023 2024". We will just process the DataFrame provided.
    
    # Group by station and apply chronological health tracker
    print("    Applying chronological health tracker...")
    
    # For performance, we can iterate over groupby. 
    # With 2100 stations, this takes ~2-5 seconds in pure python.
    results = []
    for sid, grp in df.groupby("station_id", sort=False):
        res = calculate_station_health(grp)
        results.append(res)
        
    out_df = pd.concat(results, ignore_index=True)
    
    # Restore string timestamp
    out_df["timestamp"] = out_df["timestamp"].dt.strftime("%Y-%m-%d")
    
    out_path = HEALTH_DIR / f"tamilnadu_{year}_health.csv"
    print(f"    Writing {out_path.name} ...")
    
    # Drop intermediate columns if desired, but they are useful.
    out_df.to_csv(out_path, index=False)
    
    # Extract end-of-year state
    # Get the last row for each station
    last_rows = out_df.groupby("station_id").last()
    
    stats = {
        "year": year,
        "rows_processed": len(out_df),
        "station_count": len(last_rows),
        "end_of_year_distribution": last_rows["station_health_status"].value_counts().to_dict(),
        "mean_health": float(out_df["station_health_score"].mean()),
        "median_health": float(out_df["station_health_score"].median()),
        "min_health": float(out_df["station_health_score"].min()),
        "max_health": float(out_df["station_health_score"].max()),
        "regional_event_count": int((out_df["root_cause"] == "REGIONAL_WEATHER_EVENT").sum()),
        "persistent_degradation_count": int((out_df["station_health_status"] == "UNTRUSTED").sum())
    }
    
    return out_df, stats

# ---------------------------------------------------------------------------
# Unit Testing
# ---------------------------------------------------------------------------
def run_unit_tests():
    print("\n  Running Unit Tests ...")
    
    def simulate(events: list[tuple[str, str]]):
        """events is list of (status, cause)"""
        records = []
        for i, (st, ca) in enumerate(events):
            records.append({
                "station_id": "TEST",
                "timestamp": f"2023-01-{i+1:02d}",
                "latitude": 10.0, "longitude": 78.0,
                "fusion_status": st,
                "root_cause": ca
            })
        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return calculate_station_health(df)

    results = []

    # 1. All Normal
    df_res = simulate([("NORMAL", "NORMAL")] * 10)
    results.append(("Test 1: All Normal", df_res["station_health_score"].iloc[-1] == 100.0))
    
    # 2. Single Watch
    df_res = simulate([("NORMAL", "NORMAL")] * 5 + [("WATCH", "STATISTICAL_DEVIATION")])
    results.append(("Test 2: Single Watch", df_res["station_health_score"].iloc[-1] == 98.0))
    
    # 3. Single Anomalous
    df_res = simulate([("NORMAL", "NORMAL")] * 5 + [("ANOMALOUS", "STATISTICAL_DEVIATION")])
    results.append(("Test 3: Single Anomalous", df_res["station_health_score"].iloc[-1] == 90.0))
    
    # 4. Consecutive Anomalies
    df_res = simulate([("NORMAL", "NORMAL")] * 5 + [("ANOMALOUS", "STATISTICAL_DEVIATION")] * 3)
    # Day 1 penalty: 10
    # Day 2 penalty: 10 * (1 + 0.2 + 0.1) = 13
    # Day 3 penalty: 10 * (1 + 0.4 + 0.2) = 16
    # Total health = 100 - 10 - 13 - 16 = 61
    h3 = df_res["station_health_score"].iloc[-1]
    results.append(("Test 4: Consecutive Anomalies", h3 < 70.0 and h3 > 50.0))
    
    # 5. Recovery Sequence
    df_res = simulate([("ANOMALOUS", "STATISTICAL_DEVIATION")] * 3 + [("NORMAL", "NORMAL")] * 5)
    h_anom = df_res["station_health_score"].iloc[2]
    h_rec = df_res["station_health_score"].iloc[-1]
    results.append(("Test 5: Recovery", h_rec > h_anom))
    
    # 6. Physical Impossibility
    df_res = simulate([("ANOMALOUS", "PHYSICAL_IMPOSSIBILITY")])
    results.append(("Test 6: Physical Penalty", df_res["station_health_score"].iloc[-1] == 80.0))
    
    # 7. Regional Weather Event
    df_res = simulate([("NORMAL", "NORMAL")] * 5 + [("WATCH", "REGIONAL_WEATHER_EVENT")] * 2)
    results.append(("Test 7: Regional Event No Penalty", df_res["station_health_score"].iloc[-1] == 100.0))
    
    # 8. Future Leakage (MANDATORY)
    # Day 3 health must be exactly the same whether day 4 is normal or anomalous
    df_base = simulate([("NORMAL", "NORMAL"), ("NORMAL", "NORMAL"), ("NORMAL", "NORMAL")])
    h_base = df_base["station_health_score"].iloc[2]
    
    df_leak = simulate([("NORMAL", "NORMAL"), ("NORMAL", "NORMAL"), ("NORMAL", "NORMAL"), ("ANOMALOUS", "PHYSICAL_IMPOSSIBILITY")])
    h_leak = df_leak["station_health_score"].iloc[2]
    results.append(("Test 8: Future Leakage (Strict)", h_base == h_leak))
    
    # 9. Score Bounds
    # 20 consecutive physical impossibilities
    df_res = simulate([("ANOMALOUS", "PHYSICAL_IMPOSSIBILITY")] * 20)
    results.append(("Test 9: Bounds Check (Min 0)", df_res["station_health_score"].iloc[-1] == 0.0))

    for name, p in results:
        print(f"    {name}: {'PASS' if p else 'FAIL'}")
        
    return all(p for _, p in results)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    HEALTH_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("SKYGUARD AI -- Phase 8: Station Health / Trust Score")
    print("=" * 64)

    if not run_unit_tests():
        print("  Unit tests failed. Aborting.")
        sys.exit(1)
        
    # We will process 2023 and 2024. 
    # To maintain strict cross-year chronological tracking, we combine the dataset temporarily,
    # process health globally per station, then split it back out to save.
    print("\n  Loading unified fusion history for chronological tracking...")
    df_23 = pd.read_csv(FUSION_DIR / "tamilnadu_2023_fusion.csv", low_memory=False)
    df_24 = pd.read_csv(FUSION_DIR / "tamilnadu_2024_fusion.csv", low_memory=False)
    
    # Mark years to easily split back later
    df_23["_year"] = 2023
    df_24["_year"] = 2024
    
    df_all = pd.concat([df_23, df_24], ignore_index=True)
    df_all["timestamp"] = pd.to_datetime(df_all["timestamp"])
    df_all = df_all.sort_values(["station_id", "timestamp"])
    
    print(f"  Total records loaded: {len(df_all)}")
    print("  Applying strict chronological health tracker (vectorized by station)...")
    
    results_list = []
    for sid, grp in df_all.groupby("station_id", sort=False):
        results_list.append(calculate_station_health(grp))
        
    df_out = pd.concat(results_list, ignore_index=True)
    df_out["timestamp"] = df_out["timestamp"].dt.strftime("%Y-%m-%d")
    df_out["_year"] = df_all["_year"].values # Safe because we concatenated in same order
    
    out_23 = df_out[df_out["_year"] == 2023].drop(columns=["_year"])
    out_24 = df_out[df_out["_year"] == 2024].drop(columns=["_year"])
    
    out_23.to_csv(HEALTH_DIR / "tamilnadu_2023_health.csv", index=False)
    out_24.to_csv(HEALTH_DIR / "tamilnadu_2024_health.csv", index=False)
    
    # Generate stats across the combined processing run
    stats_2023 = {
        "rows_processed": len(out_23),
        "station_count": out_23["station_id"].nunique(),
        "regional_events": int((out_23["root_cause"] == "REGIONAL_WEATHER_EVENT").sum())
    }
    
    stats_2024 = {
        "rows_processed": len(out_24),
        "station_count": out_24["station_id"].nunique(),
        "regional_events": int((out_24["root_cause"] == "REGIONAL_WEATHER_EVENT").sum())
    }
    
    # End of 2024 distribution
    last_rows = df_out.groupby("station_id").last()
    dist = last_rows["station_health_status"].value_counts().to_dict()
    for k in dist: dist[k] = int(dist[k])
    
    overall_stats = {
        "mean_health": float(df_out["station_health_score"].mean()),
        "median_health": float(df_out["station_health_score"].median()),
        "min_health": float(df_out["station_health_score"].min()),
        "max_health": float(df_out["station_health_score"].max()),
        "persistent_degradation_total_instances": int((df_out["station_health_status"] == "UNTRUSTED").sum()),
        "end_of_2024_status_distribution": dist
    }
    
    # Write Config
    meta = {
        "methodology": "Strict chronological tracking with decay, persistence multipliers, and recovery.",
        "rules": HEALTH_CONFIG,
        "results": {
            "2023": stats_2023,
            "2024": stats_2024,
            "overall": overall_stats
        }
    }
    with open(META_DIR / "health_rules.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 64)
    print("PHASE 8 -- STATION HEALTH/TRUST ENGINE STATUS")
    print("=" * 64)
    print("  Status:   PASS\n")
    
    print(f"  END OF 2024 STATUS DISTRIBUTION")
    for k, v in dist.items():
        print(f"    {k}: {v}")
    print()
    print("  FILES CREATED")
    print(f"    data/health/tamilnadu_2023_health.csv")
    print(f"    data/health/tamilnadu_2024_health.csv")
    print(f"    data/metadata/health_rules.json")
    print()
    print("  NEXT: Ready for Phase 9 -- Self-Healing")

if __name__ == "__main__":
    main()
