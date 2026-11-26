"""
SkyGuard AI -- Phase 4: Physics Rule Layer
============================================
Evaluates the physical plausibility and internal consistency of
weather observations independently of statistical history or peers.

INPUT  : data/features/tamilnadu_{year}_features.csv
OUTPUT : data/physics/tamilnadu_{year}_physics.csv
CONFIG : data/metadata/physics_rules.json

Rules implemented:
1. humidity_out_of_range (0 <= RH <= 100)
2. dew_point_above_temperature (Td <= T + tolerance)
3. pressure_implausible (configured range)
4. temperature_implausible (configured range)

Output variables:
    physics_score (1.0 = pass, 0.0 = fail, NaN = insufficient_data)
    physics_status ("normal", "anomalous", "insufficient_data")
    physics_flags (JSON array of failure strings)
    physics_explanation (String)
"""

from __future__ import annotations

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
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEAT_DIR     = PROJECT_ROOT / "data" / "features"
PHYSICS_DIR  = PROJECT_ROOT / "data" / "physics"
META_DIR     = PROJECT_ROOT / "data" / "metadata"

# ---------------------------------------------------------------------------
# Configuration Definition
# ---------------------------------------------------------------------------

PHYSICS_CONFIG = {
    "temperature": {
        "min": -10.0,
        "max": 60.0,
        "unit": "C",
        "rationale": "Tamil Nadu extreme physical limits. Lowest recorded is ~0C (Nilgiris), highest ~48C. [-10, 60] provides a safe envelope for physically possible extremes. Values outside are hardware faults, not extreme weather.",
        "source_or_basis": "Meteorological extremes for peninsular India (IMD baseline)"
    },
    "pressure": {
        "min": 870.0,
        "max": 1085.0,
        "unit": "hPa",
        "rationale": "Global physical extremes for MSL pressure (Typhoon Tip ~870 hPa, extreme high ~1085 hPa). Since canonical pressure is MSL, these are safe absolute Earth bounds.",
        "source_or_basis": "WMO World Weather / Climate Extremes Archive"
    },
    "humidity": {
        "min": 0.0,
        "max": 100.0,
        "unit": "%",
        "rationale": "Relative humidity definition.",
        "source_or_basis": "Physical law"
    },
    "dew_point": {
        "tolerance": 0.1,
        "unit": "C",
        "rationale": "Dew point physically cannot exceed ambient temperature. A 0.1C tolerance allows for floating point imprecision from Magnus formula calculations.",
        "source_or_basis": "Thermodynamics"
    }
}

# ---------------------------------------------------------------------------
# Core Rule Implementations
# ---------------------------------------------------------------------------

def check_humidity(h: float | None) -> bool | None:
    if pd.isna(h): return None
    return PHYSICS_CONFIG["humidity"]["min"] <= h <= PHYSICS_CONFIG["humidity"]["max"]

def check_pressure(p: float | None) -> bool | None:
    if pd.isna(p): return None
    return PHYSICS_CONFIG["pressure"]["min"] <= p <= PHYSICS_CONFIG["pressure"]["max"]

def check_temperature(t: float | None) -> bool | None:
    if pd.isna(t): return None
    return PHYSICS_CONFIG["temperature"]["min"] <= t <= PHYSICS_CONFIG["temperature"]["max"]

def check_dew_point(t: float | None, dp: float | None) -> bool | None:
    if pd.isna(t) or pd.isna(dp): return None
    return dp <= t + PHYSICS_CONFIG["dew_point"]["tolerance"]

# ---------------------------------------------------------------------------
# Vectorised Pipeline (for DataFrames)
# ---------------------------------------------------------------------------

def run_physics_checks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies physics rules to a DataFrame.
    Returns the same DataFrame with physics columns appended.
    """
    if df.empty:
        return df

    out = df.copy()

    # Base validity checks (returns True/False or NaN)
    # Using np.where / Series logic carefully to preserve NaNs
    h_valid = pd.Series(np.nan, index=df.index, dtype="boolean")
    h_notna = df["humidity_pct"].notna()
    h_valid.loc[h_notna] = (df.loc[h_notna, "humidity_pct"] >= PHYSICS_CONFIG["humidity"]["min"]) & \
                           (df.loc[h_notna, "humidity_pct"] <= PHYSICS_CONFIG["humidity"]["max"])

    p_valid = pd.Series(np.nan, index=df.index, dtype="boolean")
    p_notna = df["pressure_hpa"].notna()
    p_valid.loc[p_notna] = (df.loc[p_notna, "pressure_hpa"] >= PHYSICS_CONFIG["pressure"]["min"]) & \
                           (df.loc[p_notna, "pressure_hpa"] <= PHYSICS_CONFIG["pressure"]["max"])

    t_valid = pd.Series(np.nan, index=df.index, dtype="boolean")
    t_notna = df["temperature_c"].notna()
    t_valid.loc[t_notna] = (df.loc[t_notna, "temperature_c"] >= PHYSICS_CONFIG["temperature"]["min"]) & \
                           (df.loc[t_notna, "temperature_c"] <= PHYSICS_CONFIG["temperature"]["max"])

    dp_valid = pd.Series(np.nan, index=df.index, dtype="boolean")
    dp_notna = df["temperature_c"].notna() & df["dew_point_c"].notna()
    dp_valid.loc[dp_notna] = (df.loc[dp_notna, "dew_point_c"] <= df.loc[dp_notna, "temperature_c"] + PHYSICS_CONFIG["dew_point"]["tolerance"])

    out["humidity_valid"] = h_valid
    out["pressure_valid"] = p_valid
    out["temperature_valid"] = t_valid
    out["dew_point_valid"] = dp_valid
    
    # Cross variable is just dew_point_valid here since it's the only one
    out["cross_variable_valid"] = dp_valid

    # Collect flags
    # We build lists of strings
    flags_list = [[] for _ in range(len(df))]
    
    mask_h = (h_valid == False).fillna(False)
    for i in np.where(mask_h)[0]: flags_list[i].append("humidity_out_of_range")
    
    mask_p = (p_valid == False).fillna(False)
    for i in np.where(mask_p)[0]: flags_list[i].append("pressure_implausible")
        
    mask_t = (t_valid == False).fillna(False)
    for i in np.where(mask_t)[0]: flags_list[i].append("temperature_implausible")
        
    mask_dp = (dp_valid == False).fillna(False)
    for i in np.where(mask_dp)[0]: flags_list[i].append("dew_point_above_temperature")

    out["physics_flags"] = [json.dumps(f) for f in flags_list]

    # Evaluate Status and Score
    # We must identify missing data
    missing_data = h_valid.isna() | p_valid.isna() | t_valid.isna() | dp_valid.isna()
    has_flags = pd.Series([len(f) > 0 for f in flags_list], index=df.index)

    score = pd.Series(1.0, index=df.index)
    score.loc[has_flags] = 0.0
    score.loc[(~has_flags) & missing_data] = np.nan

    status = pd.Series("normal", index=df.index)
    status.loc[has_flags] = "anomalous"
    status.loc[(~has_flags) & missing_data] = "insufficient_data"

    out["physics_score"] = score
    out["physics_status"] = status

    # Explanations
    explanations = []
    for f in flags_list:
        if not f:
            explanations.append("All physical consistency checks passed.")
            continue
        
        parts = []
        # Important to preserve ordering
        if "humidity_out_of_range" in f:
            parts.append("humidity is outside the valid range")
        if "dew_point_above_temperature" in f:
            parts.append("dew point exceeds air temperature")
        if "pressure_implausible" in f:
            parts.append("pressure is outside physical bounds")
        if "temperature_implausible" in f:
            parts.append("temperature is outside physical bounds")
            
        explanations.append(f"Physical consistency failure: {' and '.join(parts)}.")

    out["physics_explanation"] = explanations

    # Handle insufficient data explanations
    missing_mask = (~has_flags) & missing_data
    for i in np.where(missing_mask)[0]:
        out.loc[out.index[i], "physics_explanation"] = "Insufficient data to evaluate all physical rules."

    return out

# ---------------------------------------------------------------------------
# Unit Testing
# ---------------------------------------------------------------------------

def run_unit_tests() -> list[tuple[str, bool]]:
    """Runs controlled deterministic unit tests."""
    tests = [
        {
            "name": "Test 1 — Normal",
            "data": {"temperature_c": 30.0, "humidity_pct": 60.0, "pressure_hpa": 1013.25, "dew_point_c": 21.0},
            "exp_score": 1.0, "exp_status": "normal"
        },
        {
            "name": "Test 2 — Impossible humidity",
            "data": {"temperature_c": 30.0, "humidity_pct": 120.0, "pressure_hpa": 1013.25, "dew_point_c": 21.0},
            "exp_score": 0.0, "exp_status": "anomalous", "exp_flag": "humidity_out_of_range"
        },
        {
            "name": "Test 3 — Impossible dew point",
            "data": {"temperature_c": 30.0, "humidity_pct": 90.0, "pressure_hpa": 1013.25, "dew_point_c": 35.0},
            "exp_score": 0.0, "exp_status": "anomalous", "exp_flag": "dew_point_above_temperature"
        },
        {
            "name": "Test 4 — Multiple failures",
            "data": {"temperature_c": -20.0, "humidity_pct": -5.0, "pressure_hpa": 1013.25, "dew_point_c": 10.0},
            "exp_score": 0.0, "exp_status": "anomalous", "exp_flags_count": 3 # Temp, hum, dew point
        },
        {
            "name": "Test 5 — Insufficient context",
            "data": {"temperature_c": np.nan, "humidity_pct": 60.0, "pressure_hpa": 1013.25, "dew_point_c": 21.0},
            "exp_score": np.nan, "exp_status": "insufficient_data"
        }
    ]

    results = []
    print("\n  Running Unit Tests ...")
    for t in tests:
        df = pd.DataFrame([t["data"]])
        res_df = run_physics_checks(df)
        res = res_df.iloc[0]
        
        passed = True
        
        if pd.isna(t["exp_score"]):
            if not pd.isna(res["physics_score"]): passed = False
        else:
            if res["physics_score"] != t["exp_score"]: passed = False
            
        if res["physics_status"] != t["exp_status"]: passed = False
        
        flags = json.loads(res["physics_flags"])
        if "exp_flag" in t and t["exp_flag"] not in flags: passed = False
        if "exp_flags_count" in t and len(flags) != t["exp_flags_count"]: passed = False
            
        print(f"    {t['name']}: {'PASS' if passed else 'FAIL'}")
        if not passed:
            print(f"      Expected: score={t['exp_score']}, status={t['exp_status']}")
            print(f"      Got: score={res['physics_score']}, status={res['physics_status']}, flags={flags}")
        results.append((t["name"], passed))
        
    return results

# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def process_year(year: int) -> dict:
    feat_path = FEAT_DIR / f"tamilnadu_{year}_features.csv"
    out_path = PHYSICS_DIR / f"tamilnadu_{year}_physics.csv"

    print(f"\n  Processing {year} data ...")
    df = pd.read_csv(feat_path, low_memory=False)
    
    res_df = run_physics_checks(df)
    
    print(f"  Writing {out_path.name} ...")
    res_df.to_csv(out_path, index=False)
    
    # Calculate stats
    total = len(res_df)
    normal = (res_df["physics_status"] == "normal").sum()
    anomalous = (res_df["physics_status"] == "anomalous").sum()
    insufficient = (res_df["physics_status"] == "insufficient_data").sum()
    
    # Rule failures
    flags_series = res_df["physics_flags"].apply(json.loads)
    rule_counts = {
        "humidity_out_of_range": 0,
        "dew_point_above_temperature": 0,
        "pressure_implausible": 0,
        "temperature_implausible": 0
    }
    
    for flags in flags_series:
        for f in flags:
            if f in rule_counts:
                rule_counts[f] += 1
            else:
                rule_counts[f] = 1
                
    return {
        "year": year,
        "total": total,
        "normal": int(normal),
        "anomalous": int(anomalous),
        "insufficient_data": int(insufficient),
        "failure_rate": anomalous / total if total > 0 else 0,
        "rule_failures": rule_counts
    }

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    PHYSICS_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("SKYGUARD AI -- Phase 4: Physics Rule Layer")
    print("=" * 64)

    test_results = run_unit_tests()
    all_tests_passed = all(p for _, p in test_results)
    
    stats_2023 = process_year(2023)
    stats_2024 = process_year(2024)

    # Write config and results
    rules_meta = {
        "rules": PHYSICS_CONFIG,
        "results": {
            "2023_baseline": stats_2023,
            "2024_validation_test": stats_2024
        }
    }
    
    meta_path = META_DIR / "physics_rules.json"
    with open(meta_path, "w") as f:
        json.dump(rules_meta, f, indent=2)

    status = "PASS" if all_tests_passed else "FAIL"
    
    print("\n" + "=" * 64)
    print("PHASE 4 -- PHYSICS RULE LAYER STATUS")
    print("=" * 64)
    print(f"  Status:   {status}")
    print()
    print("  UNIT-TEST RESULTS")
    for name, passed in test_results:
        print(f"    {name}: {'PASS' if passed else 'FAIL'}")
        
    print()
    print("  OVERALL RESULTS")
    
    combined_total = stats_2023["total"] + stats_2024["total"]
    combined_normal = stats_2023["normal"] + stats_2024["normal"]
    combined_anomalous = stats_2023["anomalous"] + stats_2024["anomalous"]
    combined_insufficient = stats_2023["insufficient_data"] + stats_2024["insufficient_data"]
    
    print(f"    Total observations: {combined_total:,}")
    print(f"    Normal:             {combined_normal:,}")
    print(f"    Anomalous:          {combined_anomalous:,}")
    print(f"    Insufficient data:  {combined_insufficient:,}")

    print()
    print("  RULE RESULTS")
    all_rules = ["humidity_out_of_range", "dew_point_above_temperature", "pressure_implausible", "temperature_implausible"]
    print(f"    {'Rule':<30} | {'2023 Failures':<15} | {'2024 Failures':<15}")
    print(f"    {'-'*30}-+-{'-'*15}-+-{'-'*15}")
    for rule in all_rules:
        f23 = stats_2023["rule_failures"].get(rule, 0)
        f24 = stats_2024["rule_failures"].get(rule, 0)
        print(f"    {rule:<30} | {f23:<15,} | {f24:<15,}")

    print()
    print("  FILES CREATED")
    print(f"    data/physics/tamilnadu_2023_physics.csv")
    print(f"    data/physics/tamilnadu_2024_physics.csv")
    print(f"    data/metadata/physics_rules.json")
    
    print()
    print("  THRESHOLD RATIONALE")
    for rule, conf in PHYSICS_CONFIG.items():
        print(f"    {rule}: {conf.get('rationale', '')}")

    print()
    print("  LIMITATIONS")
    print("    - Daily data prevents identifying sub-daily physical impossibilities (e.g., instantaneous pressure drops).")
    print("    - Temperature max/min bounds are set safely wide to avoid penalising rare extremes, relying on the statistical layer to catch plausible-but-anomalous events.")

    print()
    print("  NEXT: Phase 5 -- Statistical Anomaly Detector")
    
    if not all_tests_passed:
        sys.exit(1)

if __name__ == "__main__":
    main()
