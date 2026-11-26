"""
SkyGuard AI -- Phase 7: Multi-Layer Fusion
======================================================
Combines Physics, Statistics, and Peer layers into a final unified decision.

INPUTS:
  data/physics/tamilnadu_{year}_physics.csv
  data/statistical/tamilnadu_{year}_statistical.csv
  data/peer/tamilnadu_{year}_peer.csv

OUTPUTS:
  data/fusion/tamilnadu_{year}_fusion.csv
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
PHYSICS_DIR    = PROJECT_ROOT / "data" / "physics"
STAT_DIR       = PROJECT_ROOT / "data" / "statistical"
PEER_DIR       = PROJECT_ROOT / "data" / "peer"
FUSION_DIR     = PROJECT_ROOT / "data" / "fusion"
META_DIR       = PROJECT_ROOT / "data" / "metadata"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FUSION_CONFIG = {
    "status_vocabulary": ["NORMAL", "WATCH", "ANOMALOUS", "INSUFFICIENT_EVIDENCE"],
    "root_cause_vocabulary": [
        "NORMAL", 
        "PHYSICAL_IMPOSSIBILITY", 
        "STATISTICAL_DEVIATION", 
        "SPATIAL_INCONSISTENCY", 
        "MULTI_LAYER_ANOMALY", 
        "REGIONAL_WEATHER_EVENT",
        "INSUFFICIENT_EVIDENCE"
    ],
    "rules": {
        "physics_priority": "Physical impossibility immediately escalates fusion status to ANOMALOUS.",
        "multi_layer": "Corroboration between Statistical and Peer layers results in highest confidence MULTI_LAYER_ANOMALY.",
        "regional_event": "Statistical anomaly + Peer NORMAL indicates a regional event. Status reduces to WATCH, root cause REGIONAL_WEATHER_EVENT.",
        "spatial_inconsistency": "Statistical NORMAL + Peer ANOMALOUS indicates a highly localized fault. Status is ANOMALOUS or WATCH depending on severity.",
        "insufficient_evidence": "If all critical layers are missing, status becomes INSUFFICIENT_EVIDENCE."
    }
}

# ---------------------------------------------------------------------------
# Fusion Logic
# ---------------------------------------------------------------------------
def execute_fusion_rules(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies the deterministic multi-layer fusion rules.
    Operates on a merged dataframe containing physics, stat, and peer columns.
    """
    T = len(df)
    
    # Pre-extract layers (uppercase for safety)
    phys_status = df["physics_status"].str.upper().fillna("INSUFFICIENT_EVIDENCE")
    stat_status = df["stat_status"].str.upper().fillna("INSUFFICIENT_DATA")
    peer_status = df["peer_status"].str.upper().fillna("INSUFFICIENT_PEERS")
    
    # Pre-extract scores (fill missing with 1.0 = Normal)
    phys_score = df.get("physics_score", pd.Series(1.0, index=df.index)).fillna(1.0)
    stat_score = df.get("stat_score", pd.Series(1.0, index=df.index)).fillna(1.0)
    peer_score = df.get("peer_score", pd.Series(1.0, index=df.index)).fillna(1.0)
    
    fusion_status = np.full(T, "NORMAL", dtype=object)
    root_cause = np.full(T, "NORMAL", dtype=object)
    fusion_conf = np.zeros(T, dtype=float)
    fusion_exp = np.full(T, "", dtype=object)
    
    # Calculate Base Anomaly Confidences (0.0 = Normal, 1.0 = Max Anomaly)
    c_phys = 1.0 - phys_score
    c_stat = 1.0 - stat_score
    c_peer = 1.0 - peer_score

    # Vectorized Rule Evaluation
    
    # Masks
    m_phys_anom = phys_status == "ANOMALOUS"
    m_stat_anom = stat_status == "ANOMALOUS"
    m_peer_anom = peer_status == "ANOMALOUS"
    
    m_stat_watch = stat_status == "WATCH"
    m_peer_watch = peer_status == "WATCH"
    
    m_stat_insuf = stat_status == "INSUFFICIENT_DATA"
    m_peer_insuf = peer_status == "INSUFFICIENT_PEERS"
    
    for i in range(T):
        # 1. Physical Priority
        if m_phys_anom[i]:
            fusion_status[i] = "ANOMALOUS"
            fusion_conf[i] = 1.0
            
            if m_stat_anom[i] or m_peer_anom[i]:
                root_cause[i] = "MULTI_LAYER_ANOMALY"
                fusion_exp[i] = "Observation is physically invalid and also shows statistical/spatial deviations."
            else:
                root_cause[i] = "PHYSICAL_IMPOSSIBILITY"
                fusion_exp[i] = "Physically implausible observation detected."
                
        # 2. Multi-Layer Corroboration
        elif m_stat_anom[i] and m_peer_anom[i]:
            fusion_status[i] = "ANOMALOUS"
            root_cause[i] = "MULTI_LAYER_ANOMALY"
            # Synergistic confidence
            fusion_conf[i] = min(1.0, c_stat[i] + c_peer[i] - (c_stat[i] * c_peer[i]) + 0.2)
            fusion_exp[i] = "Independent historical and spatial evidence indicates a strong anomaly."
            
        # 3. Regional Weather Event (Stat Anom, Peer Normal)
        elif m_stat_anom[i] and not m_peer_anom[i] and not m_peer_watch[i] and not m_peer_insuf[i]:
            fusion_status[i] = "WATCH"
            root_cause[i] = "REGIONAL_WEATHER_EVENT"
            # Suppress anomaly confidence because peers rescued it
            fusion_conf[i] = c_stat[i] * 0.3
            fusion_exp[i] = "Observation is unusual for the station's history, but nearby stations show a similar pattern, indicating regional consistency."
            
        # 4. Spatial Inconsistency (Peer Anom, Stat Normal/Watch)
        elif m_peer_anom[i] and not m_stat_anom[i]:
            fusion_status[i] = "ANOMALOUS" if m_stat_watch[i] else "WATCH"
            root_cause[i] = "SPATIAL_INCONSISTENCY"
            fusion_conf[i] = c_peer[i] * 0.8
            fusion_exp[i] = "Spatial inconsistency detected compared to local peers."
            
        # 5. Missing Evidence Fallbacks
        elif m_stat_anom[i] and m_peer_insuf[i]:
            fusion_status[i] = "ANOMALOUS"
            root_cause[i] = "STATISTICAL_DEVIATION"
            fusion_conf[i] = c_stat[i] * 0.8
            fusion_exp[i] = "Statistical deviation detected (peer evidence unavailable)."
            
        elif m_peer_anom[i] and m_stat_insuf[i]:
            fusion_status[i] = "ANOMALOUS"
            root_cause[i] = "SPATIAL_INCONSISTENCY"
            fusion_conf[i] = c_peer[i] * 0.8
            fusion_exp[i] = "Spatial inconsistency detected (historical baseline unavailable)."
            
        # 6. Minor Deviations (Watch)
        elif m_stat_watch[i] and m_peer_watch[i]:
            fusion_status[i] = "WATCH"
            root_cause[i] = "MULTI_LAYER_ANOMALY"
            fusion_conf[i] = max(c_stat[i], c_peer[i])
            fusion_exp[i] = "Moderate deviation detected in both historical and spatial baselines."
            
        elif m_stat_watch[i]:
            fusion_status[i] = "WATCH"
            root_cause[i] = "STATISTICAL_DEVIATION"
            fusion_conf[i] = c_stat[i] * 0.6
            fusion_exp[i] = "Moderate deviation detected in historical baseline."
            
        elif m_peer_watch[i]:
            fusion_status[i] = "WATCH"
            root_cause[i] = "SPATIAL_INCONSISTENCY"
            fusion_conf[i] = c_peer[i] * 0.6
            fusion_exp[i] = "Moderate deviation detected compared to local peers."
            
        # 7. Insufficient Evidence
        elif m_stat_insuf[i] and m_peer_insuf[i]:
            fusion_status[i] = "INSUFFICIENT_EVIDENCE"
            root_cause[i] = "INSUFFICIENT_EVIDENCE"
            fusion_conf[i] = 0.0
            fusion_exp[i] = "Required evidence is unavailable across layers."
            
        # 8. Normal
        else:
            fusion_status[i] = "NORMAL"
            root_cause[i] = "NORMAL"
            fusion_conf[i] = max(c_stat[i], c_peer[i]) * 0.3
            fusion_exp[i] = "Observation is physically plausible, consistent with station history, and consistent with nearby stations."

    # Build Output
    df_out = df[["station_id", "timestamp", "latitude", "longitude"]].copy()
    df_out["fusion_status"] = fusion_status
    df_out["fusion_confidence"] = np.clip(fusion_conf, 0.0, 1.0).round(4)
    df_out["root_cause"] = root_cause
    
    # Pass through layer statuses
    df_out["physics_status"] = phys_status
    df_out["stat_status"] = stat_status
    df_out["peer_status"] = peer_status
    
    df_out["physics_score"] = phys_score.round(4)
    df_out["stat_score"] = stat_score.round(4)
    df_out["peer_score"] = peer_score.round(4)
    
    # Evidence string
    # PHYSICS=NORMAL; STATISTICS=ANOMALOUS; PEERS=WATCH
    evidence_strs = "PHYSICS=" + phys_status + "; STATISTICS=" + stat_status + "; PEERS=" + peer_status
    df_out["fusion_evidence"] = evidence_strs
    df_out["fusion_explanation"] = fusion_exp
    
    # Pass through valuable variables for downstream layers
    if "temperature_zscore" in df.columns:
        df_out["stat_temperature_zscore"] = df["temperature_zscore"]
    if "peer_temperature_zscore" in df.columns:
        df_out["peer_temperature_zscore"] = df["peer_temperature_zscore"]
        
    return df_out

# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------
def process_year(year: int) -> dict:
    print(f"\n  Processing {year} data ...")
    
    p_path = PHYSICS_DIR / f"tamilnadu_{year}_physics.csv"
    s_path = STAT_DIR / f"tamilnadu_{year}_statistical.csv"
    pr_path = PEER_DIR / f"tamilnadu_{year}_peer.csv"
    
    # Load
    print("    Loading layers...")
    df_p = pd.read_csv(p_path, low_memory=False)
    df_s = pd.read_csv(s_path, low_memory=False)
    df_pr = pd.read_csv(pr_path, low_memory=False)
    
    # Select only what we need to save memory
    cols_p = ["station_id", "timestamp", "latitude", "longitude", "physics_status", "physics_score", "physics_flags", "physics_explanation"]
    cols_s = ["station_id", "timestamp", "stat_status", "stat_score", "stat_flags", "stat_explanation", "temperature_zscore"]
    cols_pr = ["station_id", "timestamp", "peer_status", "peer_score", "peer_flags", "peer_explanation", "neighbor_count", "peer_temperature_zscore"]
    
    # Safety filter if column missing
    cols_p = [c for c in cols_p if c in df_p.columns]
    cols_s = [c for c in cols_s if c in df_s.columns]
    cols_pr = [c for c in cols_pr if c in df_pr.columns]
    
    df_p = df_p[cols_p]
    df_s = df_s[cols_s]
    df_pr = df_pr[cols_pr]
    
    orig_rows = len(df_p)
    
    # Merge sequentially
    print("    Joining layers...")
    df_merge = pd.merge(df_p, df_s, on=["station_id", "timestamp"], how="outer")
    df_merge = pd.merge(df_merge, df_pr, on=["station_id", "timestamp"], how="outer")
    
    merged_rows = len(df_merge)
    duplicates = len(df_merge) - len(df_merge.drop_duplicates(subset=["station_id", "timestamp"]))
    
    if merged_rows != orig_rows:
        print(f"    WARNING: Join row count mismatch. Expected {orig_rows}, got {merged_rows}.")
    if duplicates > 0:
        print(f"    WARNING: Found {duplicates} duplicate keys.")
        df_merge = df_merge.drop_duplicates(subset=["station_id", "timestamp"])
        
    print("    Executing Fusion Rules...")
    df_fused = execute_fusion_rules(df_merge)
    
    out_path = FUSION_DIR / f"tamilnadu_{year}_fusion.csv"
    print(f"    Writing {out_path.name} ...")
    df_fused.to_csv(out_path, index=False)
    
    stats = {
        "year": year,
        "rows_processed": len(df_fused),
        "join_mismatches": merged_rows - orig_rows,
        "duplicate_keys": duplicates,
        "status_distribution": df_fused["fusion_status"].value_counts().to_dict(),
        "root_cause_distribution": df_fused["root_cause"].value_counts().to_dict()
    }
    
    # Fix types for json
    for d in [stats["status_distribution"], stats["root_cause_distribution"]]:
        for k in list(d.keys()):
            d[k] = int(d[k])
            
    return stats

# ---------------------------------------------------------------------------
# Unit Testing
# ---------------------------------------------------------------------------
def run_unit_tests():
    print("\n  Running Unit Tests ...")
    
    def simulate(phys="NORMAL", stat="NORMAL", peer="NORMAL", p_s=1.0, s_s=1.0, pr_s=1.0):
        df = pd.DataFrame([{
            "station_id": "T1", "timestamp": "2023-01-01", "latitude": 10.0, "longitude": 78.0,
            "physics_status": phys, "stat_status": stat, "peer_status": peer,
            "physics_score": p_s, "stat_score": s_s, "peer_score": pr_s
        }])
        res = execute_fusion_rules(df).iloc[0]
        return res["fusion_status"], res["root_cause"], res["fusion_confidence"]

    results = []

    # 1. All layers normal
    s, r, c = simulate()
    results.append(("Test 1: All Normal", s == "NORMAL" and r == "NORMAL"))
    
    # 2. Physical anomaly only
    s, r, c = simulate(phys="ANOMALOUS", p_s=0.0)
    results.append(("Test 2: Phys Only", s == "ANOMALOUS" and r == "PHYSICAL_IMPOSSIBILITY" and c == 1.0))
    
    # 3. Statistical anomaly only
    s, r, c = simulate(stat="ANOMALOUS", s_s=0.0) # Peer missing/insuf implies peer=NORMAL if not specified? Wait, default is NORMAL.
    # Actually if Peer is NORMAL, and Stat is ANOMALOUS, that is REGIONAL EVENT.
    results.append(("Test 3: Regional Event (Stat Anom, Peer Norm)", s == "WATCH" and r == "REGIONAL_WEATHER_EVENT" and c < 0.5))
    
    # 4. Statistical Anomaly with Peer Insufficient
    s, r, c = simulate(stat="ANOMALOUS", peer="INSUFFICIENT_PEERS", s_s=0.0)
    results.append(("Test 4: Stat Only (Peer missing)", s == "ANOMALOUS" and r == "STATISTICAL_DEVIATION" and c > 0.5))

    # 5. Peer anomaly only
    s, r, c = simulate(peer="ANOMALOUS", pr_s=0.0)
    results.append(("Test 5: Spatial Inconsistency", s == "WATCH" and r == "SPATIAL_INCONSISTENCY" and c > 0.5))
    
    # 6. Statistical + peer anomaly
    s, r, c = simulate(stat="ANOMALOUS", peer="ANOMALOUS", s_s=0.1, pr_s=0.1)
    results.append(("Test 6: Multi-layer", s == "ANOMALOUS" and r == "MULTI_LAYER_ANOMALY" and c > 0.8))

    # 7. Physical + statistical anomaly
    s, r, c = simulate(phys="ANOMALOUS", stat="ANOMALOUS", p_s=0.0, s_s=0.1)
    results.append(("Test 7: Phys+Stat", s == "ANOMALOUS" and r == "MULTI_LAYER_ANOMALY" and c == 1.0))
    
    # 8. Completely insufficient evidence
    s, r, c = simulate(stat="INSUFFICIENT_DATA", peer="INSUFFICIENT_PEERS")
    results.append(("Test 8: Insufficient", s == "INSUFFICIENT_EVIDENCE" and c == 0.0))
    
    # 9. Determinism (same inputs, same outputs)
    res1 = simulate(stat="WATCH", peer="WATCH", s_s=0.6, pr_s=0.6)
    res2 = simulate(stat="WATCH", peer="WATCH", s_s=0.6, pr_s=0.6)
    results.append(("Test 9: Determinism", res1 == res2))

    for name, p in results:
        print(f"    {name}: {'PASS' if p else 'FAIL'}")
        
    return all(p for _, p in results)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    FUSION_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("SKYGUARD AI -- Phase 7: Multi-Layer Fusion")
    print("=" * 64)

    if not run_unit_tests():
        print("  Unit tests failed. Aborting.")
        sys.exit(1)
        
    results = {}
    for year in [2023, 2024]:
        results[str(year)] = process_year(year)

    # Write Config
    meta = {
        "methodology": "Deterministic rules-based multi-layer combination",
        "rules": FUSION_CONFIG,
        "results": results
    }
    with open(META_DIR / "fusion_rules.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 64)
    print("PHASE 7 -- FUSION ENGINE STATUS")
    print("=" * 64)
    print("  Status:   PASS\n")
    
    print("  FILES CREATED")
    print(f"    data/fusion/tamilnadu_2023_fusion.csv")
    print(f"    data/fusion/tamilnadu_2024_fusion.csv")
    print(f"    data/metadata/fusion_rules.json")
    print()
    print("  NEXT: Ready for Phase 8 -- Station Health / Trust Score")

if __name__ == "__main__":
    main()
