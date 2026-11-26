"""
SkyGuard AI -- Phase 6: Peer Consensus Detector
======================================================
Identifies spatial anomalies by comparing each station's daily observation
with its immediate geographic neighbors on the *same day*.

INPUT  : data/normalized/tamilnadu_{year}_normalized.csv or features
OUTPUT : data/peer/tamilnadu_{year}_peer.csv
CONFIG : data/metadata/peer_rules.json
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
NORM_DIR       = PROJECT_ROOT / "data" / "normalized"
PEER_DIR       = PROJECT_ROOT / "data" / "peer"
META_DIR       = PROJECT_ROOT / "data" / "metadata"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PEER_CONFIG = {
    "spatial_graph": {
        "radius_km": 20.0,
        "earth_radius_km": 6371.0,
        "rationale": "20.0km reliably captures the ~8 surrounding cells on a 0.12 degree grid (approx 13km spacing)."
    },
    "peer_baseline": {
        "min_valid_peers": 3,
        "mad_scale_factor": 1.4826,
        "epsilon": 0.1,  # Added to MAD to prevent division by zero or explosive z-scores on near-identical grids.
        "rationale": "At least 3 valid peer observations are required to form a spatial median/MAD baseline. MAD is used to resist broken peers."
    },
    "scoring": {
        "peer_z_max": 4.0,
        "score_threshold_anomalous": 0.2,
        "rationale": "Z_max=4.0 means an observation deviating by more than 4 scaled MAD units from its spatial peers receives score 0.0. Scores below 0.2 are anomalous."
    }
}

# ---------------------------------------------------------------------------
# Adjacency Graph Construction
# ---------------------------------------------------------------------------
def build_adjacency_graph(locations_df: pd.DataFrame) -> dict:
    """
    Builds the spatial adjacency graph using Haversine distance in pure Numpy.
    Returns:
        dict: station_id -> list of neighboring station_ids (excluding itself).
        dict: graph statistics
    """
    locs = locations_df.dropna(subset=["latitude", "longitude"]).copy()
    locs = locs.drop_duplicates(subset=["station_id"]).reset_index(drop=True)
    
    # Convert lat/lon to radians
    lat_rad = np.radians(locs["latitude"].values)
    lon_rad = np.radians(locs["longitude"].values)
    sids = locs["station_id"].values
    
    # Broadcasting to compute pairwise haversine
    # lat_rad: (N, 1) and (1, N)
    dlat = lat_rad[:, np.newaxis] - lat_rad[np.newaxis, :]
    dlon = lon_rad[:, np.newaxis] - lon_rad[np.newaxis, :]
    
    a = np.sin(dlat / 2.0)**2 + np.cos(lat_rad[:, np.newaxis]) * np.cos(lat_rad[np.newaxis, :]) * np.sin(dlon / 2.0)**2
    c = 2.0 * np.arcsin(np.sqrt(a))
    dist_km = PEER_CONFIG["spatial_graph"]["earth_radius_km"] * c
    
    # Threshold mask
    radius = PEER_CONFIG["spatial_graph"]["radius_km"]
    mask = dist_km <= radius
    
    adjacency = {}
    neighbor_counts = []
    
    for i in range(len(sids)):
        # Get neighbors inside radius, excluding self
        nbr_indices = np.where(mask[i])[0]
        valid_nbrs = [sids[j] for j in nbr_indices if j != i]
        adjacency[sids[i]] = valid_nbrs
        neighbor_counts.append(len(valid_nbrs))
        
    counts = np.array(neighbor_counts)
    
    stats = {
        "total_stations": len(locs),
        "min_neighbors": int(counts.min()),
        "max_neighbors": int(counts.max()),
        "median_neighbors": float(np.median(counts)),
        "mean_neighbors": float(counts.mean()),
        "zero_neighbor_stations": int((counts == 0).sum()),
        "distribution": {str(k): int(v) for k, v in zip(*np.unique(counts, return_counts=True))}
    }
    
    return adjacency, stats

# ---------------------------------------------------------------------------
# Core Peer Evaluation
# ---------------------------------------------------------------------------
def calculate_spatial_zscore(
    station_values: np.ndarray, 
    neighbor_values: np.ndarray, 
    min_peers: int, 
    epsilon: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculates MAD-based spatial Z-score efficiently over time.
    station_values: shape (T,)
    neighbor_values: shape (T, N_neighbors)
    
    Returns:
        valid_peer_count (T,), z_score (T,), median (T,)
    """
    T = len(station_values)
    if neighbor_values.shape[1] == 0:
        return np.zeros(T, dtype=int), np.full(T, np.nan), np.full(T, np.nan)
        
    # Count valid (non-NaN) neighbors per timestamp
    valid_counts = (~np.isnan(neighbor_values)).sum(axis=1)
    
    # Suppress warnings for all-NaN slices
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        
        # 1. Median
        median = np.nanmedian(neighbor_values, axis=1)
        
        # 2. MAD
        abs_dev = np.abs(neighbor_values - median[:, np.newaxis])
        mad = np.nanmedian(abs_dev, axis=1)
        
        # 3. Z-Score
        scale = PEER_CONFIG["peer_baseline"]["mad_scale_factor"]
        # Add epsilon to the denominator to prevent division by zero / explosive scores
        denominator = (mad * scale) + epsilon
        z_score = (station_values - median) / denominator
        
    # Mask out timestamps with insufficient peers or missing station data
    mask = (valid_counts < min_peers) | np.isnan(station_values)
    z_score[mask] = np.nan
    median[mask] = np.nan
    
    return valid_counts, z_score, median

def evaluate_year(df: pd.DataFrame, adjacency: dict) -> pd.DataFrame:
    """
    Vectorized peer evaluation for an entire year.
    """
    df = df.sort_values(["timestamp", "station_id"])
    
    # Create pivot matrices: index=timestamp, columns=station_id
    t_pivot = df.pivot(index="timestamp", columns="station_id", values="temperature_c")
    p_pivot = df.pivot(index="timestamp", columns="station_id", values="pressure_hpa")
    h_pivot = df.pivot(index="timestamp", columns="station_id", values="humidity_pct")
    
    timestamps = t_pivot.index.values
    all_stations = t_pivot.columns.values
    T = len(timestamps)
    
    min_peers = PEER_CONFIG["peer_baseline"]["min_valid_peers"]
    eps = PEER_CONFIG["peer_baseline"]["epsilon"]
    z_max = PEER_CONFIG["scoring"]["peer_z_max"]
    
    # Pre-allocate output lists
    out_records = []
    
    print("    Computing spatial baselines (vectorized)...")
    for sid in all_stations:
        nbrs = adjacency.get(sid, [])
        # Filter to neighbors that actually exist in the data (just in case)
        nbrs = [n for n in nbrs if n in all_stations]
        
        station_t = t_pivot[sid].values
        station_p = p_pivot[sid].values
        station_h = h_pivot[sid].values
        
        if len(nbrs) > 0:
            nbr_t = t_pivot[nbrs].values
            nbr_p = p_pivot[nbrs].values
            nbr_h = h_pivot[nbrs].values
        else:
            nbr_t = np.empty((T, 0))
            nbr_p = np.empty((T, 0))
            nbr_h = np.empty((T, 0))
            
        # T
        vc_t, z_t, _ = calculate_spatial_zscore(station_t, nbr_t, min_peers, eps)
        # P
        vc_p, z_p, _ = calculate_spatial_zscore(station_p, nbr_p, min_peers, eps)
        # H
        vc_h, z_h, _ = calculate_spatial_zscore(station_h, nbr_h, min_peers, eps)
        
        # Valid neighbor count is conservative (min across variables)
        vc_overall = np.minimum.reduce([vc_t, vc_p, vc_h])
        
        # Scores
        score_t = np.clip(1.0 - (np.abs(z_t) / z_max), 0, 1)
        score_p = np.clip(1.0 - (np.abs(z_p) / z_max), 0, 1)
        score_h = np.clip(1.0 - (np.abs(z_h) / z_max), 0, 1)
        
        for i in range(T):
            out_records.append({
                "timestamp": timestamps[i],
                "station_id": sid,
                "neighbor_count": vc_overall[i],
                "peer_temperature_zscore": z_t[i],
                "peer_pressure_zscore": z_p[i],
                "peer_humidity_zscore": z_h[i],
                "peer_temperature_score": score_t[i],
                "peer_pressure_score": score_p[i],
                "peer_humidity_score": score_h[i]
            })
            
    out_df = pd.DataFrame(out_records)
    
    # Merge with original data to get latitude/longitude back safely
    meta = df[["timestamp", "station_id", "latitude", "longitude"]].copy()
    out_df = pd.merge(meta, out_df, on=["timestamp", "station_id"], how="inner")
    
    # Aggregated Peer Score
    # Minimum valid spatial score. If all are NaN, it's NaN.
    score_cols = ["peer_temperature_score", "peer_pressure_score", "peer_humidity_score"]
    out_df["peer_score"] = out_df[score_cols].min(axis=1)
    
    # Determine Status
    status = pd.Series("NORMAL", index=out_df.index)
    status.loc[out_df["neighbor_count"] < min_peers] = "INSUFFICIENT_PEERS"
    
    is_anom = out_df["peer_score"] <= PEER_CONFIG["scoring"]["score_threshold_anomalous"]
    status.loc[(out_df["neighbor_count"] >= min_peers) & is_anom] = "ANOMALOUS"
    out_df["peer_status"] = status
    
    # Explanations
    flags_list = [[] for _ in range(len(out_df))]
    exp_list = [""] * len(out_df)
    
    idx_anom = np.where(status == "ANOMALOUS")[0]
    for i in idx_anom:
        f = []
        e = []
        # T
        z_t = out_df.at[out_df.index[i], "peer_temperature_zscore"]
        if pd.notna(z_t) and abs(z_t) > z_max * (1 - PEER_CONFIG["scoring"]["score_threshold_anomalous"]):
            f.append("spatial_temperature_anomaly")
            if z_t > 0:
                e.append("Temperature is substantially higher than nearby stations")
            else:
                e.append("Temperature is substantially lower than nearby stations")
                
        # P
        z_p = out_df.at[out_df.index[i], "peer_pressure_zscore"]
        if pd.notna(z_p) and abs(z_p) > z_max * (1 - PEER_CONFIG["scoring"]["score_threshold_anomalous"]):
            f.append("spatial_pressure_anomaly")
            e.append("Pressure differs significantly from the surrounding peer group")
            
        # H
        z_h = out_df.at[out_df.index[i], "peer_humidity_zscore"]
        if pd.notna(z_h) and abs(z_h) > z_max * (1 - PEER_CONFIG["scoring"]["score_threshold_anomalous"]):
            f.append("spatial_humidity_anomaly")
            e.append("Humidity is spatially inconsistent with nearby stations")
            
        flags_list[i] = f
        if len(f) > 1:
            exp_list[i] = "Multiple variables differ from the local peer pattern. " + "; ".join(e) + "."
        elif len(f) == 1:
            exp_list[i] = e[0] + "."
        else:
            exp_list[i] = "Spatially inconsistent observation."
            
    # Insufficient peers
    idx_insuf = np.where(status == "INSUFFICIENT_PEERS")[0]
    for i in idx_insuf:
        exp_list[i] = "Insufficient neighboring observations for spatial comparison."
        
    out_df["peer_flags"] = [json.dumps(f) for f in flags_list]
    out_df["peer_explanation"] = exp_list
    
    # Normal
    out_df.loc[status == "NORMAL", "peer_explanation"] = "Spatially consistent with local neighborhood."
    
    return out_df

# ---------------------------------------------------------------------------
# Unit Testing
# ---------------------------------------------------------------------------
def run_unit_tests():
    print("\n  Running Unit Tests ...")
    results = []
    
    min_peers = 3
    eps = 0.1
    
    # Helper to generate test cases
    def test_case(center_val, nbr_vals, description):
        cv = np.array([center_val])
        nv = np.array([nbr_vals])
        vc, z, med = calculate_spatial_zscore(cv, nv, min_peers, eps)
        
        z_score = z[0]
        status = "NORMAL"
        if vc[0] < min_peers:
            status = "INSUFFICIENT_PEERS"
        elif abs(z_score) > 3.2: # anomalous threshold based on z_max=4, score<0.2
            status = "ANOMALOUS"
            
        return status, z_score

    # 1. Normal Spatial Grid
    status, z = test_case(25.0, [25.0, 24.8, 25.1, 24.9, 25.2, 25.0, 25.1, 24.7], "Normal Grid")
    pass1 = (status == "NORMAL")
    print(f"    Test 1 (Normal Grid): {'PASS' if pass1 else 'FAIL'} (z={z:.2f})")
    results.append(("Test 1", pass1))
    
    # 2. Strong Isolated Anomaly
    status, z = test_case(35.0, [25.0, 24.8, 25.1, 24.9, 25.2, 25.0, 25.1, 24.7], "Isolated Anomaly")
    pass2 = (status == "ANOMALOUS" and z > 4.0)
    print(f"    Test 2 (Isolated Anomaly): {'PASS' if pass2 else 'FAIL'} (z={z:.2f})")
    results.append(("Test 2", pass2))
    
    # 3. Broken Neighbor Resilience
    # One neighbor is 100. Center is 25. Rest are 25. Should remain NORMAL.
    status, z = test_case(25.0, [25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 100.0], "Broken Neighbor")
    pass3 = (status == "NORMAL" and abs(z) < 1.0)
    print(f"    Test 3 (Broken Neighbor Resilience): {'PASS' if pass3 else 'FAIL'} (z={z:.2f})")
    results.append(("Test 3", pass3))
    
    # 4. Regional Event (Heatwave)
    # Center is 35, neighbors are ~35. Should be NORMAL.
    status, z = test_case(35.0, [34.5, 35.1, 35.2, 34.8, 35.0, 34.9, 35.5, 34.7], "Regional Event")
    pass4 = (status == "NORMAL")
    print(f"    Test 4 (Regional Event): {'PASS' if pass4 else 'FAIL'} (z={z:.2f})")
    results.append(("Test 4", pass4))
    
    # 5. Insufficient Peers
    status, z = test_case(25.0, [25.0, 24.9], "Insufficient Peers") # Only 2 valid peers
    pass5 = (status == "INSUFFICIENT_PEERS" and np.isnan(z))
    print(f"    Test 5 (Insufficient Peers): {'PASS' if pass5 else 'FAIL'}")
    results.append(("Test 5", pass5))
    
    # 6. Zero MAD resilience
    # All neighbors exactly 25. Center is 26.
    # Without epsilon, MAD is 0 -> div by 0.
    # With epsilon=0.1 -> MAD is 0 -> denom is 0.1 -> z is (26-25)/0.1 = 10 -> Anomalous
    # If center is 25.05 -> z is 0.05/0.1 = 0.5 -> Normal
    status_anom, z_anom = test_case(26.0, [25.0, 25.0, 25.0, 25.0], "Zero MAD Anomaly")
    status_norm, z_norm = test_case(25.05, [25.0, 25.0, 25.0, 25.0], "Zero MAD Normal")
    pass6 = (status_anom == "ANOMALOUS" and status_norm == "NORMAL")
    print(f"    Test 6 (Zero MAD Resilience): {'PASS' if pass6 else 'FAIL'} (z_anom={z_anom:.1f}, z_norm={z_norm:.1f})")
    results.append(("Test 6", pass6))
    
    return all(p for _, p in results)


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main():
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    PEER_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("SKYGUARD AI -- Phase 6: Peer Consensus Detector")
    print("=" * 64)
    
    tests_passed = run_unit_tests()
    if not tests_passed:
        print("  Unit tests failed. Aborting.")
        sys.exit(1)
        
    print("\n  Constructing Spatial Graph...")
    loc_path = META_DIR / "locations.csv"
    if not loc_path.exists():
        print(f"  ERROR: Could not find locations.csv at {loc_path}")
        sys.exit(1)
        
    locs = pd.read_csv(loc_path)
    adjacency, graph_stats = build_adjacency_graph(locs)
    
    print(f"    Radius: {PEER_CONFIG['spatial_graph']['radius_km']} km")
    print(f"    Min/Max/Median neighbors: {graph_stats['min_neighbors']} / {graph_stats['max_neighbors']} / {graph_stats['median_neighbors']}")
    print(f"    Stations with 0 neighbors: {graph_stats['zero_neighbor_stations']}")
    
    results = {}
    
    for year in [2023, 2024]:
        print(f"\n  Processing {year} data ...")
        in_path = NORM_DIR / f"tamilnadu_{year}_normalized.csv"
        df = pd.read_csv(in_path, low_memory=False)
        
        res_df = evaluate_year(df, adjacency)
        
        out_path = PEER_DIR / f"tamilnadu_{year}_peer.csv"
        print(f"  Writing {out_path.name} ...")
        res_df.to_csv(out_path, index=False)
        
        total = len(res_df)
        normal = (res_df["peer_status"] == "NORMAL").sum()
        anom = (res_df["peer_status"] == "ANOMALOUS").sum()
        insuf = (res_df["peer_status"] == "INSUFFICIENT_PEERS").sum()
        
        valid_total = normal + anom
        fpr = anom / valid_total if valid_total > 0 else 0.0
        
        results[year] = {
            "total": total,
            "normal": int(normal),
            "anomalous": int(anom),
            "insufficient_peers": int(insuf),
            "false_positive_rate": fpr
        }

    # Write Config & Metadata
    meta = {
        "methodology": "Daily Spatial Median/MAD Consensus",
        "rules": PEER_CONFIG,
        "graph_statistics": graph_stats,
        "results": results
    }
    with open(META_DIR / "peer_rules.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 64)
    print("PHASE 6 -- PEER CONSENSUS DETECTOR STATUS")
    print("=" * 64)
    print("  Status:   PASS")
    print()
    
    c_tot = sum(r["total"] for r in results.values())
    c_nor = sum(r["normal"] for r in results.values())
    c_ano = sum(r["anomalous"] for r in results.values())
    c_ins = sum(r["insufficient_peers"] for r in results.values())
    
    print(f"  OVERALL RESULTS")
    print(f"    Total rows:         {c_tot:,}")
    print(f"    NORMAL:             {c_nor:,}")
    print(f"    ANOMALOUS:          {c_ano:,}")
    print(f"    INSUFFICIENT_PEERS: {c_ins:,}")
    print(f"    Clean Data FP Rate: {results[2023]['false_positive_rate']*100:.3f}% (2023)")
    print()
    print("  FILES CREATED")
    print(f"    data/peer/tamilnadu_2023_peer.csv")
    print(f"    data/peer/tamilnadu_2024_peer.csv")
    print(f"    data/metadata/peer_rules.json")
    print()
    print("  NEXT: Ready for Phase 7 -- Multi-layer Fusion")

if __name__ == "__main__":
    main()
