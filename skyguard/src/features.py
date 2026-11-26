"""
SkyGuard AI -- Phase 3: Feature Engine
=======================================
Converts the canonical normalized daily observations into the
feature set required by all downstream SkyGuard detection layers.

INPUT  : data/normalized/tamilnadu_{year}_normalized.csv  (via data_loader.py)
OUTPUT : data/features/tamilnadu_{year}_features.csv

Temporal rule -- CRITICAL
--------------------------
The source dataset is DAILY, not hourly.
All rolling windows are in observation-days, not clock hours:
    short_window  = 7 observations
    long_window   = 30 observations
    ewma_span     = 14 observations
Missing dates are preserved as absent rows (never interpolated).
Elapsed time between observations is computed explicitly.
No future observations are used for any feature at timestamp T.

Dew-point formula
-----------------
Magnus approximation (Alduchov and Eskridge, 1996):
    a = 17.625,  b = 243.04 C
    gamma(T, RH) = ln(RH/100) + (a*T)/(b+T)
    dew_point    = (b * gamma) / (a - gamma)

Architecture boundary
----------------------
This phase produces ONLY features.
It does NOT classify anomalies.
It does NOT compute peer/spatial features.
It does NOT introduce any ML model.

Usage
-----
    python src/features.py                     # both years
    python src/features.py --year 2023         # single year
    python src/features.py --validate-only     # re-validate existing files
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
META_DIR     = PROJECT_ROOT / "data" / "metadata"

# ---------------------------------------------------------------------------
# Window constants  (all in observation-day units)
# ---------------------------------------------------------------------------
SHORT_WIN  = 7    # 7 days
LONG_WIN   = 30   # 30 days
EWMA_SPAN  = 14   # EWMA span in days

# Magnus constants (Alduchov & Eskridge, 1996)
MAGNUS_A = 17.625
MAGNUS_B = 243.04   # degrees C

# Minimum std to avoid division by zero in z-score
MIN_STD = 1e-6

# Columns always carried forward from canonical schema
IDENTITY_COLS = [
    "timestamp", "station_id", "latitude", "longitude",
    "elevation_m", "city", "district", "source",
]

# Core measurement columns
MEAS_COLS = ["temperature_c", "pressure_hpa", "humidity_pct"]


# ===========================================================================
# Core feature computation
# ===========================================================================

def _rolling_stats(
    group: pd.DataFrame,
    col: str,
    window: int,
    suffix: str,
) -> pd.DataFrame:
    """
    Compute rolling mean, std, min, max for `col` over `window` observations.
    Uses min_periods=2 so features become available as soon as 2 obs exist.
    Rolling is over sorted chronological position -- no future leak.
    Returns a DataFrame with columns named <col>_mean_<suffix> etc.
    """
    r = group[col].rolling(window=window, min_periods=2)
    out = pd.DataFrame(index=group.index)
    out[f"{col}_mean_{suffix}"] = r.mean()
    out[f"{col}_std_{suffix}"]  = r.std(ddof=1)
    if window == SHORT_WIN:          # min/max only for 7-day (keeps output lean)
        out[f"{col}_min_{suffix}"]  = r.min()
        out[f"{col}_max_{suffix}"]  = r.max()
    return out


def _ewma(group: pd.DataFrame, col: str, span: int) -> pd.Series:
    """
    Exponentially weighted moving average over chronological order.
    adjust=False => recursive EWMA; no future leak.
    """
    return group[col].ewm(span=span, adjust=False).mean()


def _dew_point(temp_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    """
    Dew point via Magnus formula (Alduchov & Eskridge 1996).
        gamma = ln(RH/100) + (a*T)/(b+T)
        Td    = (b * gamma) / (a - gamma)

    Returns NaN where RH <= 0 or the formula is undefined.
    """
    # Guard: RH must be > 0
    rh_safe = rh_pct.where(rh_pct > 0, other=np.nan)
    gamma = np.log(rh_safe / 100.0) + (MAGNUS_A * temp_c) / (MAGNUS_B + temp_c)
    denom = MAGNUS_A - gamma
    # Guard: denominator near zero
    denom = denom.where(denom.abs() > 1e-9, other=np.nan)
    return (MAGNUS_B * gamma) / denom


def _rate_features(group: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-day rate of change, respecting actual elapsed time between
    successive observations (which may span multiple calendar days).

    elapsed_days = (current_timestamp - previous_timestamp).days
                   (NaN for the first observation of each station)

    rate_per_day = (current_value - previous_value) / elapsed_days
                   (NaN where elapsed_days is 0 or missing)

    observation_gap_flag = 1 when elapsed_days > 1 (missing dates between obs)
    """
    out = pd.DataFrame(index=group.index)

    ts = group["timestamp"]
    elapsed = ts.diff().dt.days          # days since previous obs; NaN for first
    out["elapsed_days"] = elapsed
    out["days_since_previous_observation"] = elapsed
    out["observation_gap_flag"] = (elapsed > 1).astype("Int8")   # 1=gap, 0=consecutive, NA=first

    safe_elapsed = elapsed.where(elapsed > 0, other=np.nan)

    for col in MEAS_COLS:
        diff = group[col].diff()
        out[f"{col.split('_')[0]}_change_abs"]      = diff.abs()
        out[f"{col.split('_')[0]}_rate_per_day"]    = diff / safe_elapsed

    return out


def _zscore_features(group: pd.DataFrame) -> pd.DataFrame:
    """
    Adaptive z-score using rolling 30-day baseline.
    z = (current - rolling_mean_30d) / rolling_std_30d

    safe: if std < MIN_STD, return NaN (not a fake large score).
    """
    out = pd.DataFrame(index=group.index)
    for col in MEAS_COLS:
        r = group[col].rolling(window=LONG_WIN, min_periods=2)
        base_mean = r.mean()
        base_std  = r.std(ddof=1)
        short_name = col.split("_")[0]
        safe_std = base_std.where(base_std >= MIN_STD, other=np.nan)
        out[f"{short_name}_zscore"] = (group[col] - base_mean) / safe_std
    return out


def _residual_features(group: pd.DataFrame) -> pd.DataFrame:
    """
    Residuals against the 7-day rolling baseline:
        residual = current_value - rolling_mean_7d
    """
    out = pd.DataFrame(index=group.index)
    for col in MEAS_COLS:
        base = group[col].rolling(window=SHORT_WIN, min_periods=2).mean()
        short_name = col.split("_")[0]
        out[f"{short_name}_residual_7d"] = group[col] - base
    return out


def _calendar_features(timestamps: pd.Series) -> pd.DataFrame:
    """
    Calendar/seasonality features from timestamp.
    No hour-of-day features (dataset is daily).
    """
    doy = timestamps.dt.dayofyear.astype(float)
    out = pd.DataFrame({
        "day_of_year":     doy.astype(int),
        "month":           timestamps.dt.month.astype(int),
        "day_of_week":     timestamps.dt.dayofweek.astype(int),
        "day_of_year_sin": np.sin(2 * np.pi * doy / 365.25),
        "day_of_year_cos": np.cos(2 * np.pi * doy / 365.25),
    }, index=timestamps.index)
    return out


def compute_station_features(group: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all Phase 3 features for a single station's chronological DataFrame.

    Called once per station_id via groupby.apply(include_groups=True).
    The group arrives pre-sorted by timestamp (enforced before groupby).
    station_id is present in the group because we use include_groups=True.
    All operations are forward-only (no future look-ahead).
    """
    g = group.reset_index(drop=True)

    # Ensure all identity + measurement columns exist in this group
    present_identity = [c for c in IDENTITY_COLS if c in g.columns]
    present_meas     = [c for c in MEAS_COLS if c in g.columns]

    parts = [g[present_identity + present_meas]]

    # --- Rolling statistics ---
    for col in present_meas:
        parts.append(_rolling_stats(g, col, SHORT_WIN,  "7d"))
        parts.append(_rolling_stats(g, col, LONG_WIN,   "30d"))

    # --- EWMA ---
    ewma_df = pd.DataFrame(index=g.index)
    for col in present_meas:
        short = col.split("_")[0]
        ewma_df[f"{short}_ewma_{EWMA_SPAN}d"] = _ewma(g, col, EWMA_SPAN)
    parts.append(ewma_df)

    # --- Rate of change + elapsed time + gap flag ---
    parts.append(_rate_features(g))

    # --- Dew point ---
    dp = _dew_point(g["temperature_c"], g["humidity_pct"])
    dp_df = pd.DataFrame({
        "dew_point_c":             dp,
        "dew_point_depression_c":  g["temperature_c"] - dp,
    }, index=g.index)
    parts.append(dp_df)

    # --- Calendar / seasonality ---
    parts.append(_calendar_features(g["timestamp"]))

    # --- Residuals (vs 7-day baseline) ---
    parts.append(_residual_features(g))

    # --- Z-scores (vs 30-day rolling baseline) ---
    parts.append(_zscore_features(g))

    result = pd.concat(parts, axis=1)

    # Drop exact duplicate columns (can arise if identity cols appear in multiple parts)
    result = result.loc[:, ~result.columns.duplicated()]

    return result


# ===========================================================================
# Build pipeline
# ===========================================================================

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the feature engine to a normalized canonical DataFrame.

    Parameters
    ----------
    df : pd.DataFrame  -- canonical normalized obs (one or multiple stations)

    Returns
    -------
    pd.DataFrame  -- same rows, with all Phase 3 features appended.

    Notes
    -----
    * Sorts by (station_id, timestamp) before processing.
    * Processes each station individually to avoid Pandas 3.x groupby restrictions.
    * Never interpolates missing dates.
    * Never uses future observations.
    """
    if df.empty:
        return df

    # Enforce chronological order per station
    df = df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Process per station. Pandas 3.x removed include_groups=True from apply().
    # Using a manual loop over unique station_ids is clean, transparent,
    # and avoids all groupby key-column restrictions.
    # With 2,100 stations x ~659 rows each, vectorised ops inside each station
    # keep this fast (no Python row-loops over individual obs).
    station_frames = []
    for sid, grp in df.groupby("station_id", sort=False):
        station_frames.append(compute_station_features(grp))

    features = pd.concat(station_frames, ignore_index=True)

    # Re-sort output chronologically within stations
    features = features.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    return features


# ===========================================================================
# Validation
# ===========================================================================

def validate_features(df_feat: pd.DataFrame, df_norm: pd.DataFrame, label: str) -> dict:
    """
    Automated validation of the feature output against the normalized input.
    Returns a structured report dict.
    """
    report = {"label": label, "errors": [], "warnings": [], "stats": {}}
    n_feat = len(df_feat)
    n_norm = len(df_norm)

    # --- Row count ---
    if n_feat != n_norm:
        report["errors"].append(
            f"ROW MISMATCH: normalized={n_norm:,}, features={n_feat:,}"
        )
    else:
        report["stats"]["rows"] = n_feat

    # --- Station count ---
    feat_stations = df_feat["station_id"].nunique()
    norm_stations = df_norm["station_id"].nunique()
    if feat_stations != norm_stations:
        report["errors"].append(
            f"STATION MISMATCH: normalized={norm_stations}, features={feat_stations}"
        )
    report["stats"]["stations"] = feat_stations

    # --- Canonical cols preserved ---
    identity = ["timestamp", "station_id", "latitude", "longitude",
                "elevation_m", "city", "district", "source"]
    missing_id = [c for c in identity if c not in df_feat.columns]
    if missing_id:
        report["errors"].append(f"MISSING canonical cols: {missing_id}")

    # --- Required feature columns present ---
    required_feat_cols = [
        "temperature_c_mean_7d", "temperature_c_std_7d",
        "temperature_c_mean_30d", "temperature_c_std_30d",
        "pressure_hpa_mean_7d",   "pressure_hpa_std_7d",
        "humidity_pct_mean_7d",   "humidity_pct_std_7d",
        "temperature_ewma_14d",   "pressure_ewma_14d", "humidity_ewma_14d",
        "temperature_rate_per_day", "pressure_rate_per_day", "humidity_rate_per_day",
        "elapsed_days", "days_since_previous_observation", "observation_gap_flag",
        "dew_point_c", "dew_point_depression_c",
        "day_of_year", "month", "day_of_week",
        "day_of_year_sin", "day_of_year_cos",
        "temperature_residual_7d", "pressure_residual_7d", "humidity_residual_7d",
        "temperature_zscore", "pressure_zscore", "humidity_zscore",
        "temperature_change_abs", "pressure_change_abs", "humidity_change_abs",
    ]
    missing_feats = [c for c in required_feat_cols if c not in df_feat.columns]
    if missing_feats:
        report["errors"].append(f"MISSING required feature cols: {missing_feats}")

    # --- Infinite values ---
    num_cols = df_feat.select_dtypes(include=[np.number]).columns
    inf_counts = {c: int(np.isinf(df_feat[c]).sum())
                  for c in num_cols if np.isinf(df_feat[c]).sum() > 0}
    if inf_counts:
        report["errors"].append(f"INFINITE values in: {inf_counts}")

    # --- NaN counts for key features ---
    nan_counts = {}
    for col in required_feat_cols:
        if col in df_feat.columns:
            nc = int(df_feat[col].isna().sum())
            if nc:
                nan_counts[col] = nc
    report["stats"]["nan_counts_key_features"] = nan_counts

    # --- Dew point sanity: dew_point_c <= temperature_c ---
    if "dew_point_c" in df_feat.columns:
        valid_dp = df_feat[["temperature_c", "dew_point_c"]].dropna()
        violations = (valid_dp["dew_point_c"] > valid_dp["temperature_c"] + 0.01).sum()
        if violations:
            report["warnings"].append(
                f"PHYSICS: dew_point_c > temperature_c in {int(violations)} rows "
                "(may indicate extreme/invalid RH; will be caught by physics detector)"
            )
        report["stats"]["dew_point_violations"] = int(violations)

    # --- Rate features with multi-day gaps ---
    if "elapsed_days" in df_feat.columns:
        gaps = df_feat["observation_gap_flag"]
        total_gaps = int(gaps.eq(1).sum())
        report["stats"]["observation_gaps_detected"] = total_gaps

        # Sanity: elapsed_days should not be negative
        neg_elapsed = int((df_feat["elapsed_days"].dropna() < 0).sum())
        if neg_elapsed:
            report["errors"].append(f"RATE: {neg_elapsed} negative elapsed_days")

    # --- Chronological ordering ---
    for sid, grp in df_feat.groupby("station_id"):
        if not grp["timestamp"].is_monotonic_increasing:
            report["errors"].append(
                f"ORDER: station {sid} is not chronologically sorted"
            )
            break  # one example is enough

    # --- Feature count ---
    feat_only = [c for c in df_feat.columns
                 if c not in (IDENTITY_COLS + MEAS_COLS)]
    report["stats"]["feature_count"] = len(feat_only)
    report["stats"]["feature_names"] = feat_only

    return report


# ===========================================================================
# Feature metadata
# ===========================================================================

def build_feature_definitions() -> dict:
    return {
        "_meta": {
            "phase": 3,
            "temporal_unit": "days",
            "short_window_days": SHORT_WIN,
            "long_window_days": LONG_WIN,
            "ewma_span_days": EWMA_SPAN,
            "uses_future_data": False,
            "dew_point_formula": "Magnus (Alduchov & Eskridge 1996): a=17.625, b=243.04",
            "min_std_for_zscore": MIN_STD,
        },
        # -- Rolling statistics --
        "temperature_c_mean_7d":   {"source_fields": ["temperature_c"], "method": "rolling mean", "window": "7 days", "units": "C", "uses_future_data": False, "purpose": "short-term temperature baseline"},
        "temperature_c_std_7d":    {"source_fields": ["temperature_c"], "method": "rolling std (ddof=1)", "window": "7 days", "units": "C", "uses_future_data": False, "purpose": "short-term temperature variability; spike/freeze detection"},
        "temperature_c_min_7d":    {"source_fields": ["temperature_c"], "method": "rolling min", "window": "7 days", "units": "C", "uses_future_data": False, "purpose": "short-term temperature floor"},
        "temperature_c_max_7d":    {"source_fields": ["temperature_c"], "method": "rolling max", "window": "7 days", "units": "C", "uses_future_data": False, "purpose": "short-term temperature ceiling"},
        "temperature_c_mean_30d":  {"source_fields": ["temperature_c"], "method": "rolling mean", "window": "30 days", "units": "C", "uses_future_data": False, "purpose": "long-term seasonal temperature baseline"},
        "temperature_c_std_30d":   {"source_fields": ["temperature_c"], "method": "rolling std (ddof=1)", "window": "30 days", "units": "C", "uses_future_data": False, "purpose": "long-term temperature variability"},
        "pressure_hpa_mean_7d":    {"source_fields": ["pressure_hpa"], "method": "rolling mean", "window": "7 days", "units": "hPa", "uses_future_data": False, "purpose": "short-term pressure baseline"},
        "pressure_hpa_std_7d":     {"source_fields": ["pressure_hpa"], "method": "rolling std (ddof=1)", "window": "7 days", "units": "hPa", "uses_future_data": False, "purpose": "short-term pressure variability"},
        "pressure_hpa_min_7d":     {"source_fields": ["pressure_hpa"], "method": "rolling min", "window": "7 days", "units": "hPa", "uses_future_data": False, "purpose": "short-term pressure floor"},
        "pressure_hpa_max_7d":     {"source_fields": ["pressure_hpa"], "method": "rolling max", "window": "7 days", "units": "hPa", "uses_future_data": False, "purpose": "short-term pressure ceiling"},
        "pressure_hpa_mean_30d":   {"source_fields": ["pressure_hpa"], "method": "rolling mean", "window": "30 days", "units": "hPa", "uses_future_data": False, "purpose": "long-term pressure baseline"},
        "pressure_hpa_std_30d":    {"source_fields": ["pressure_hpa"], "method": "rolling std (ddof=1)", "window": "30 days", "units": "hPa", "uses_future_data": False, "purpose": "long-term pressure variability"},
        "humidity_pct_mean_7d":    {"source_fields": ["humidity_pct"], "method": "rolling mean", "window": "7 days", "units": "%", "uses_future_data": False, "purpose": "short-term humidity baseline"},
        "humidity_pct_std_7d":     {"source_fields": ["humidity_pct"], "method": "rolling std (ddof=1)", "window": "7 days", "units": "%", "uses_future_data": False, "purpose": "short-term humidity variability"},
        "humidity_pct_min_7d":     {"source_fields": ["humidity_pct"], "method": "rolling min", "window": "7 days", "units": "%", "uses_future_data": False, "purpose": "short-term humidity floor"},
        "humidity_pct_max_7d":     {"source_fields": ["humidity_pct"], "method": "rolling max", "window": "7 days", "units": "%", "uses_future_data": False, "purpose": "short-term humidity ceiling"},
        "humidity_pct_mean_30d":   {"source_fields": ["humidity_pct"], "method": "rolling mean", "window": "30 days", "units": "%", "uses_future_data": False, "purpose": "long-term humidity baseline"},
        "humidity_pct_std_30d":    {"source_fields": ["humidity_pct"], "method": "rolling std (ddof=1)", "window": "30 days", "units": "%", "uses_future_data": False, "purpose": "long-term humidity variability"},
        # -- EWMA --
        "temperature_ewma_14d":    {"source_fields": ["temperature_c"], "method": "EWMA span=14 adjust=False", "window": "14 days", "units": "C", "uses_future_data": False, "purpose": "adaptive temperature baseline that down-weights older observations"},
        "pressure_ewma_14d":       {"source_fields": ["pressure_hpa"], "method": "EWMA span=14 adjust=False", "window": "14 days", "units": "hPa", "uses_future_data": False, "purpose": "adaptive pressure baseline"},
        "humidity_ewma_14d":       {"source_fields": ["humidity_pct"], "method": "EWMA span=14 adjust=False", "window": "14 days", "units": "%", "uses_future_data": False, "purpose": "adaptive humidity baseline"},
        # -- Rate of change --
        "elapsed_days":                     {"source_fields": ["timestamp"], "method": "timestamp.diff().dt.days", "units": "days", "uses_future_data": False, "purpose": "actual time elapsed since previous observation"},
        "days_since_previous_observation":  {"source_fields": ["timestamp"], "method": "alias of elapsed_days", "units": "days", "uses_future_data": False, "purpose": "gap-detection support"},
        "observation_gap_flag":             {"source_fields": ["timestamp"], "method": "elapsed_days > 1", "units": "binary (0/1)", "uses_future_data": False, "purpose": "flag observations where preceding dates are missing"},
        "temperature_change_abs":  {"source_fields": ["temperature_c"], "method": "abs(diff())", "units": "C", "uses_future_data": False, "purpose": "frozen-sensor preparation; magnitude of change"},
        "pressure_change_abs":     {"source_fields": ["pressure_hpa"], "method": "abs(diff())", "units": "hPa", "uses_future_data": False, "purpose": "frozen-sensor preparation"},
        "humidity_change_abs":     {"source_fields": ["humidity_pct"], "method": "abs(diff())", "units": "%", "uses_future_data": False, "purpose": "frozen-sensor preparation"},
        "temperature_rate_per_day":{"source_fields": ["temperature_c", "timestamp"], "method": "diff(temperature_c) / elapsed_days", "units": "C/day", "uses_future_data": False, "purpose": "detect unusually rapid temperature changes; respects actual elapsed time"},
        "pressure_rate_per_day":   {"source_fields": ["pressure_hpa", "timestamp"], "method": "diff(pressure_hpa) / elapsed_days", "units": "hPa/day", "uses_future_data": False, "purpose": "detect unusually rapid pressure changes"},
        "humidity_rate_per_day":   {"source_fields": ["humidity_pct", "timestamp"], "method": "diff(humidity_pct) / elapsed_days", "units": "%/day", "uses_future_data": False, "purpose": "detect unusually rapid humidity changes"},
        # -- Dew point --
        "dew_point_c":            {"source_fields": ["temperature_c", "humidity_pct"], "method": "Magnus formula a=17.625 b=243.04", "units": "C", "uses_future_data": False, "purpose": "physical consistency check: dew_point must not exceed temperature"},
        "dew_point_depression_c": {"source_fields": ["temperature_c", "dew_point_c"], "method": "temperature_c - dew_point_c", "units": "C", "uses_future_data": False, "purpose": "large depression = dry; near-zero = saturated"},
        # -- Seasonality --
        "day_of_year":      {"source_fields": ["timestamp"], "method": "dt.dayofyear", "units": "integer 1-366", "uses_future_data": False, "purpose": "seasonal position"},
        "month":            {"source_fields": ["timestamp"], "method": "dt.month", "units": "integer 1-12", "uses_future_data": False, "purpose": "seasonal grouping"},
        "day_of_week":      {"source_fields": ["timestamp"], "method": "dt.dayofweek (Mon=0)", "units": "integer 0-6", "uses_future_data": False, "purpose": "weekly cycle"},
        "day_of_year_sin":  {"source_fields": ["day_of_year"], "method": "sin(2*pi*doy/365.25)", "units": "[-1, 1]", "uses_future_data": False, "purpose": "cyclic seasonal encoding (sin component)"},
        "day_of_year_cos":  {"source_fields": ["day_of_year"], "method": "cos(2*pi*doy/365.25)", "units": "[-1, 1]", "uses_future_data": False, "purpose": "cyclic seasonal encoding (cos component)"},
        # -- Residuals --
        "temperature_residual_7d": {"source_fields": ["temperature_c", "temperature_c_mean_7d"], "method": "temperature_c - rolling_mean_7d", "units": "C", "uses_future_data": False, "purpose": "deviation from short-term temperature norm"},
        "pressure_residual_7d":    {"source_fields": ["pressure_hpa", "pressure_hpa_mean_7d"], "method": "pressure_hpa - rolling_mean_7d", "units": "hPa", "uses_future_data": False, "purpose": "deviation from short-term pressure norm"},
        "humidity_residual_7d":    {"source_fields": ["humidity_pct", "humidity_pct_mean_7d"], "method": "humidity_pct - rolling_mean_7d", "units": "%", "uses_future_data": False, "purpose": "deviation from short-term humidity norm"},
        # -- Z-scores --
        "temperature_zscore": {"source_fields": ["temperature_c", "temperature_c_mean_30d", "temperature_c_std_30d"], "method": "(value - 30d_mean) / 30d_std; NaN if std < 1e-6", "units": "dimensionless", "uses_future_data": False, "purpose": "adaptive statistical anomaly score for temperature"},
        "pressure_zscore":    {"source_fields": ["pressure_hpa", "pressure_hpa_mean_30d", "pressure_hpa_std_30d"], "method": "(value - 30d_mean) / 30d_std; NaN if std < 1e-6", "units": "dimensionless", "uses_future_data": False, "purpose": "adaptive statistical anomaly score for pressure"},
        "humidity_zscore":    {"source_fields": ["humidity_pct", "humidity_pct_mean_30d", "humidity_pct_std_30d"], "method": "(value - 30d_mean) / 30d_std; NaN if std < 1e-6", "units": "dimensionless", "uses_future_data": False, "purpose": "adaptive statistical anomaly score for humidity"},
    }


# ===========================================================================
# File I/O
# ===========================================================================

def process_year(year: int, validate: bool = True) -> dict:
    """
    Load normalized data for `year`, compute features, write output CSV.
    Returns the validation report.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loader import load_normalized

    out_path = FEAT_DIR / f"tamilnadu_{year}_features.csv"

    print(f"\n  Loading normalized {year} data ...")
    df_norm = load_normalized(year=year)
    print(f"    {len(df_norm):,} rows, {df_norm['station_id'].nunique():,} stations")

    print(f"  Computing features ...")
    df_feat = build_features(df_norm)
    print(f"    {len(df_feat):,} rows, {len(df_feat.columns)} columns")

    print(f"  Writing {out_path.name} ...")
    df_feat.to_csv(out_path, index=False)
    size_mb = out_path.stat().st_size / 1_048_576
    print(f"    Written: {size_mb:.2f} MB")

    if validate:
        print(f"  Validating ...")
        rpt = validate_features(df_feat, df_norm, str(year))
        status = "FAIL" if rpt["errors"] else ("WARN" if rpt["warnings"] else "OK")
        print(f"    [{year}] {status} | errors={len(rpt['errors'])} warnings={len(rpt['warnings'])}")
        for e in rpt["errors"]:
            print(f"      ERROR: {e}")
        for w in rpt["warnings"]:
            print(f"      WARN:  {w}")
        return rpt
    return {}


def run_sanity_checks(year: int = 2023) -> None:
    """
    Sanity-check feature output on representative locations:
    coastal, inland, higher-elevation, different districts.
    """
    feat_path = FEAT_DIR / f"tamilnadu_{year}_features.csv"
    if not feat_path.exists():
        print("  Sanity checks skipped -- feature file not found")
        return

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loader import load_locations

    locs = load_locations()

    # Select representative stations
    # Coastal (low elevation): bottom of elevation distribution
    # Higher elevation: top of elevation distribution
    # Diverse districts
    locs_sorted_elev = locs.sort_values("elevation_m")
    candidates = pd.concat([
        locs_sorted_elev.head(2),     # coastal / sea-level
        locs_sorted_elev.tail(2),     # higher elevation
        locs[locs["district"] == "Chennai"].head(1) if "Chennai" in locs["district"].values else locs.sample(1, random_state=42),
        locs[locs["district"] == "Nilgiris"].head(1) if "Nilgiris" in locs["district"].values else locs.sample(1, random_state=99),
    ]).drop_duplicates("station_id")

    check_cols = ["timestamp", "station_id", "temperature_c", "dew_point_c",
                  "dew_point_depression_c", "elapsed_days",
                  "temperature_rate_per_day", "temperature_ewma_14d",
                  "temperature_zscore", "observation_gap_flag"]

    print(f"\n  Sanity checks on {len(candidates)} representative stations:")
    for _, row in candidates.iterrows():
        sid = row["station_id"]
        feat = pd.read_csv(feat_path, dtype={"station_id": str})
        feat["timestamp"] = pd.to_datetime(feat["timestamp"])
        sub = feat[feat["station_id"] == sid].sort_values("timestamp")
        if sub.empty:
            continue

        avail = [c for c in check_cols if c in sub.columns]
        sample = sub[avail].head(10)
        print(f"\n    Station {sid}  ({row['city']}, {row['district']}, elev={row['elevation_m']}m)")
        print(sample.to_string(index=False))

        # Check dew_point <= temperature
        dp_ok = (sub["dew_point_c"].dropna() <= sub["temperature_c"].dropna()).all()
        print(f"    dew_point <= temperature: {dp_ok}")

        # Check elapsed_days for a gap region (2023 has gaps in Feb-Apr)
        gap_rows = sub[sub["observation_gap_flag"] == 1]
        if not gap_rows.empty:
            print(f"    Gap rows sample (elapsed_days > 1):")
            print(gap_rows[["timestamp", "elapsed_days", "temperature_rate_per_day"]].head(3).to_string(index=False))
        else:
            print(f"    No gap rows for this station in {year}")


# ===========================================================================
# Main
# ===========================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SkyGuard Phase 3 -- Feature Engine")
    p.add_argument("--year", type=int, choices=[2023, 2024],
                   help="Process a single year (default: both)")
    p.add_argument("--validate-only", action="store_true",
                   help="Validate existing feature files without recomputing")
    p.add_argument("--no-sanity", action="store_true",
                   help="Skip sanity checks on representative stations")
    return p.parse_args()


def main() -> None:
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    args = parse_args()
    FEAT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("SKYGUARD AI -- Phase 3: Feature Engine")
    print("=" * 64)

    years = [args.year] if args.year else [2023, 2024]
    all_reports = []

    if args.validate_only:
        print("  [validate-only] Loading existing feature files ...")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from data_loader import load_normalized
        for year in years:
            feat_path = FEAT_DIR / f"tamilnadu_{year}_features.csv"
            if not feat_path.exists():
                print(f"  ERROR: {feat_path} not found")
                continue
            df_feat = pd.read_csv(feat_path, low_memory=False)
            df_feat["timestamp"] = pd.to_datetime(df_feat["timestamp"])
            df_norm = load_normalized(year=year)
            rpt = validate_features(df_feat, df_norm, str(year))
            all_reports.append(rpt)
    else:
        for year in years:
            rpt = process_year(year, validate=True)
            all_reports.append(rpt)

    # -- Write feature definitions --
    feat_defs_path = META_DIR / "feature_definitions.json"
    with open(feat_defs_path, "w") as f:
        json.dump(build_feature_definitions(), f, indent=2)
    print(f"\n  Feature definitions written: {feat_defs_path.name}")

    # -- Sanity checks --
    if not args.no_sanity:
        run_sanity_checks(year=2023)

    # -- Final status --
    all_errors   = [e for r in all_reports for e in r.get("errors", [])]
    all_warnings = [w for r in all_reports for w in r.get("warnings", [])]

    status = "FAIL" if all_errors else ("PASS WITH WARNINGS" if all_warnings else "PASS")

    print("\n" + "=" * 64)
    print("PHASE 3 -- FEATURE ENGINE STATUS")
    print("=" * 64)
    print(f"  Status:   {status}")
    print(f"  Errors:   {len(all_errors)}")
    print(f"  Warnings: {len(all_warnings)}")
    if all_errors:
        for e in all_errors:
            print(f"    [ERROR] {e}")
    if all_warnings:
        for w in all_warnings:
            print(f"    [WARN]  {w}")

    print()
    print("  KEY STATISTICS")
    for rpt in all_reports:
        if rpt:
            s = rpt.get("stats", {})
            print(f"    [{rpt['label']}]")
            print(f"      rows:            {s.get('rows', '?'):,}")
            print(f"      stations:        {s.get('stations', '?')}")
            print(f"      features:        {s.get('feature_count', '?')}")
            print(f"      dew_pt_violat:   {s.get('dew_point_violations', 0)}")
            print(f"      gap_flags:       {s.get('observation_gaps_detected', 0)}")
            nan_summary = s.get("nan_counts_key_features", {})
            if nan_summary:
                print(f"      NaN in key feats:")
                for fname, nc in list(nan_summary.items())[:10]:
                    print(f"        {fname}: {nc:,}")

    print()
    print("  FILES CREATED")
    for year in years:
        p = FEAT_DIR / f"tamilnadu_{year}_features.csv"
        if p.exists():
            print(f"    data/features/tamilnadu_{year}_features.csv  "
                  f"({p.stat().st_size / 1_048_576:.2f} MB)")
    if feat_defs_path.exists():
        print(f"    data/metadata/feature_definitions.json")

    print()
    print("  NEXT: Phase 4 -- Physics Rule Layer")

    if all_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
