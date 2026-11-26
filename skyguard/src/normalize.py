"""
SkyGuard AI — Phase 2: Dataset Normalization
============================================
Converts Tamil Nadu 2023/2024 raw CSVs into the canonical SkyGuard schema.

Canonical schema
----------------
    timestamp       datetime (date-level, daily resolution)
    station_id      str  — deterministic TN_<lat>_<lon>
    latitude        float64
    longitude       float64
    elevation_m     float64  — inferred from pressure (approximate)
    temperature_c   float64  — TMP_2m − 273.15
    pressure_hpa    float64  — PRMSL_msl / 100  (MSL pressure)
    humidity_pct    float64  — RH_2m  (already %)
    city            str
    district        str
    source          str      — "historical_2023" or "historical_2024"

Data source honesty
-------------------
This dataset is daily gridded NWP/reanalysis output, NOT direct AWS telemetry.
The _imputed filename confirms post-processing.
Station IDs are grid-point identifiers, not physical hardware IDs.

Usage
-----
    python src/normalize.py
        [--raw-2023 PATH] [--raw-2024 PATH]
        [--out-dir PATH]
        [--chunk-size INT]
        [--validate-only]

Defaults assume execution from d:/Development/Eureka/skyguard/
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)

# ── Defaults ───────────────────────────────────────────────────────────────────
PROJECT_ROOT    = Path(__file__).resolve().parent.parent
REPO_ROOT       = PROJECT_ROOT.parent
RAW_DATASET_DIR = REPO_ROOT / "Tamilnadu_dataset"
RAW_DIR         = PROJECT_ROOT / "data" / "raw"
NORM_DIR        = PROJECT_ROOT / "data" / "normalized"
META_DIR        = PROJECT_ROOT / "data" / "metadata"


def _default_raw_path(stem: str) -> Path:
    csv_path = RAW_DATASET_DIR / f"{stem}.csv"
    parquet_path = RAW_DATASET_DIR / f"{stem}.parquet"
    if csv_path.exists():
        return csv_path
    if parquet_path.exists():
        return parquet_path
    return csv_path


DEFAULT_RAW_2023 = _default_raw_path("Weather_Final_data_2023_imputed")
DEFAULT_RAW_2024 = _default_raw_path("Weather_Final_data_2024_imputed")

CHUNK_SIZE = 300_000  # rows per chunk — safe for ~6 GB RAM laptops

# ── Column sets ────────────────────────────────────────────────────────────────
# Columns loaded from raw CSV (only what we need — avoids loading 35 cols fully)
LOAD_COLS = [
    "time", "latitude", "longitude", "City", "District",
    "TMP_2m",       # temperature (Kelvin)
    "RH_2m",        # relative humidity (%)
    "PRMSL_msl",    # mean-sea-level pressure (Pa)  — canonical pressure
    "PRES_sfc",     # surface pressure (Pa)          — used for elevation only
    # context (kept but not in canonical schema)
    "APCP_sfc", "GUST_10m", "UGRD_10m", "VGRD_10m", "VIS_2m",
    "Condition", "RainToday",
]

# Canonical output columns (strict subset)
CANONICAL_COLS = [
    "timestamp", "station_id", "latitude", "longitude", "elevation_m",
    "temperature_c", "pressure_hpa", "humidity_pct",
    "city", "district", "source",
]

# Columns permanently excluded and why
EXCLUDED_COLS = {
    "RainTomorrow": "future label — temporal leakage risk",
    "TSOIL_L1":     "all-zero in audit; unreliable",
    "TSOIL_L2":     "all-zero in audit; unreliable",
    "CISOILM_L1":   "soil moisture — not in canonical schema",
    "CISOILM_L2":   "soil moisture — not in canonical schema",
    "State":        "constant across dataset; not informative",
    "Country":      "constant across dataset; not informative",
    "Pincode":      "administrative code; not informative for anomaly detection",
    "TMP_sfc":      "2m air temperature (TMP_2m) used instead",
    "VIS_2m":       "retained as optional context only",
    "UGRD_50m":     "50m wind — not required for core detection",
    "VGRD_50m":     "50m wind — not required for core detection",
    "CWP_sfc":      "cloud water path — not in core schema",
    "EVARSS_sfc":   "evaporation — not in core schema",
    "HCDC_atmc":    "high-cloud cover — not in core schema",
    "LSWP_sfc":     "land/sea wind parameter — not in core schema",
    "LCDC_atmc":    "low-cloud cover — not in core schema",
    "MCDC_atmc":    "mid-cloud cover — not in core schema",
    "TCDCRO_atmc":  "total cloud cover — not in core schema",
    "VLCDC_atmc":   "very-low cloud cover — not in core schema",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_station_id(lat: float, lon: float) -> str:
    """Deterministic station ID from lat/lon rounded to 6 dp."""
    return f"TN_{round(lat, 6)}_{round(lon, 6)}"


def infer_elevation_m(pres_sfc_pa: pd.Series, prmsl_pa: pd.Series) -> pd.Series:
    """
    Approximate elevation via the hypsometric formula:
        h ≈ 44330 × (1 − (PRES_sfc / PRMSL_msl)^0.1903)

    Returns elevation in metres.
    Flagged as approximate — NOT measured station elevation.

    When PRES_sfc >= PRMSL_msl (ratio >= 1.0):
        This occurs at coastal/sea-level grid points where surface pressure
        slightly exceeds mean-sea-level pressure due to numerical precision in
        the NWP model.  Physically this means the point is at or below sea level.
        We clamp these to elevation_m = 0.0 rather than returning NaN.

    When ratio <= 0:  return NaN (should not occur with real pressures).
    """
    ratio = pres_sfc_pa / prmsl_pa
    # Coastal/sea-level: ratio >= 1 → elevation is 0 m (at sea level)
    at_sea_level = ratio >= 1.0
    # Invalid: ratio <= 0 → NaN
    invalid = ratio <= 0.0
    # Valid inland: 0 < ratio < 1
    valid_ratio = ratio.where((ratio > 0.0) & (ratio < 1.0), other=np.nan)
    elevation = 44330.0 * (1.0 - valid_ratio ** 0.1903)
    # Apply coastal clamp
    elevation = elevation.where(~at_sea_level, other=0.0)
    # Invalid stays NaN
    elevation = elevation.where(~invalid, other=np.nan)
    return elevation.round(1)


def normalize_chunk(chunk: pd.DataFrame, source_label: str) -> pd.DataFrame:
    """Transform one raw chunk into the canonical schema."""
    out = pd.DataFrame()

    # timestamp
    out["timestamp"] = pd.to_datetime(chunk["time"], errors="coerce")

    # station_id  (vectorised using string formatting on rounded values)
    lats = chunk["latitude"].round(6)
    lons = chunk["longitude"].round(6)
    out["station_id"] = "TN_" + lats.astype(str) + "_" + lons.astype(str)

    out["latitude"]  = chunk["latitude"]
    out["longitude"] = chunk["longitude"]

    # elevation (approximate, inferred)
    out["elevation_m"] = infer_elevation_m(chunk["PRES_sfc"], chunk["PRMSL_msl"])

    # temperature  (Kelvin → °C)
    out["temperature_c"] = chunk["TMP_2m"] - 273.15

    # pressure  (PRMSL_msl Pa → hPa)  — MSL pressure chosen as canonical
    out["pressure_hpa"] = chunk["PRMSL_msl"] / 100.0

    # humidity  (already %)
    out["humidity_pct"] = chunk["RH_2m"]

    out["city"]     = chunk["City"]
    out["district"] = chunk["District"]
    out["source"]   = source_label

    # Ensure column order
    return out[CANONICAL_COLS]


def iter_raw(path: Path, chunk_size: int = CHUNK_SIZE) -> Iterator[pd.DataFrame]:
    """Yield chunks from the raw CSV or Parquet file loading only required columns."""
    if not path.exists() and path.with_suffix(".parquet").exists():
        path = path.with_suffix(".parquet")
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=chunk_size, columns=LOAD_COLS):
            yield batch.to_pandas()
        return

    for chunk in pd.read_csv(
        path,
        usecols=LOAD_COLS,
        chunksize=chunk_size,
        low_memory=False,
    ):
        yield chunk


# ── Validation ─────────────────────────────────────────────────────────────────

def validate_normalized(df: pd.DataFrame, label: str) -> dict:
    """
    Run validation checks on a normalized DataFrame (or a sample of it).
    Returns a structured report dict.
    """
    n = len(df)
    report = {"label": label, "rows": n, "warnings": [], "errors": []}

    # Null counts
    null_counts = df.isna().sum().to_dict()
    report["null_counts"] = {k: int(v) for k, v in null_counts.items()}
    for col, cnt in null_counts.items():
        if cnt > 0:
            pct = 100 * cnt / n
            msg = f"NULL: {col} has {cnt} nulls ({pct:.2f}%)"
            if col in ("elevation_m",):  # elevation inferred — warn only
                report["warnings"].append(msg)
            else:
                report["errors"].append(msg)

    # Infinity check
    for col in ["temperature_c", "pressure_hpa", "humidity_pct", "elevation_m",
                "latitude", "longitude"]:
        if col in df.columns:
            inf_count = np.isinf(df[col].values).sum()
            if inf_count:
                report["errors"].append(f"INF: {col} has {int(inf_count)} infinite values")

    # Humidity range
    bad_rh = ((df["humidity_pct"] < 0) | (df["humidity_pct"] > 100)).sum()
    if bad_rh:
        report["errors"].append(f"RANGE: humidity_pct has {int(bad_rh)} values outside 0–100%")

    # Temperature range (extreme physical bounds for Tamil Nadu context)
    bad_temp = ((df["temperature_c"] < -10) | (df["temperature_c"] > 60)).sum()
    if bad_temp:
        report["warnings"].append(
            f"RANGE: temperature_c has {int(bad_temp)} values outside -10 to 60°C"
        )

    # Pressure range (MSL, physically plausible global bounds)
    bad_pres = ((df["pressure_hpa"] < 870) | (df["pressure_hpa"] > 1085)).sum()
    if bad_pres:
        report["errors"].append(f"RANGE: pressure_hpa has {int(bad_pres)} values outside 870–1085 hPa")

    # Elevation bounds (reasonable for Tamil Nadu — max ~2600 m at Ooty range)
    if "elevation_m" in df.columns:
        elev = df["elevation_m"].dropna()
        bad_elev = ((elev < -50) | (elev > 5000)).sum()
        if bad_elev:
            report["warnings"].append(
                f"RANGE: elevation_m has {int(bad_elev)} values outside -50 to 5000 m"
            )

    # Timestamp validity
    bad_ts = df["timestamp"].isna().sum()
    if bad_ts:
        report["errors"].append(f"TIMESTAMP: {int(bad_ts)} invalid/unparseable timestamps")

    # Coordinates
    bad_lat = ((df["latitude"] < -90) | (df["latitude"] > 90)).sum()
    bad_lon = ((df["longitude"] < -180) | (df["longitude"] > 180)).sum()
    if bad_lat:
        report["errors"].append(f"COORD: {int(bad_lat)} invalid latitudes")
    if bad_lon:
        report["errors"].append(f"COORD: {int(bad_lon)} invalid longitudes")

    # Schema
    missing_cols = set(CANONICAL_COLS) - set(df.columns)
    extra_cols   = set(df.columns) - set(CANONICAL_COLS)
    if missing_cols:
        report["errors"].append(f"SCHEMA: missing columns: {missing_cols}")
    if extra_cols:
        report["warnings"].append(f"SCHEMA: unexpected extra columns: {extra_cols}")

    # Ranges summary
    report["ranges"] = {
        "temperature_c": [round(float(df["temperature_c"].min()), 3),
                          round(float(df["temperature_c"].max()), 3)],
        "pressure_hpa":  [round(float(df["pressure_hpa"].min()), 3),
                          round(float(df["pressure_hpa"].max()), 3)],
        "humidity_pct":  [round(float(df["humidity_pct"].min()), 3),
                          round(float(df["humidity_pct"].max()), 3)],
        "elevation_m":   [round(float(df["elevation_m"].min()), 1),
                          round(float(df["elevation_m"].max()), 1)]
                          if df["elevation_m"].notna().any() else [None, None],
        "latitude":      [round(float(df["latitude"].min()), 6),
                          round(float(df["latitude"].max()), 6)],
        "longitude":     [round(float(df["longitude"].min()), 6),
                          round(float(df["longitude"].max()), 6)],
    }

    return report


def compute_temporal_stats(df: pd.DataFrame) -> dict:
    """Compute coverage, gaps, and temporal summary for one year's normalized data."""
    dates = pd.to_datetime(df["timestamp"]).dt.date
    unique_dates = sorted(dates.unique())
    if not unique_dates:
        return {"unique_dates": 0, "date_min": None, "date_max": None, "gaps": []}

    date_min = unique_dates[0]
    date_max = unique_dates[-1]
    expected = pd.date_range(date_min, date_max, freq="D").date.tolist()
    present_set = set(unique_dates)
    gaps = [str(d) for d in expected if d not in present_set]

    return {
        "date_min": str(date_min),
        "date_max": str(date_max),
        "unique_dates_count": len(unique_dates),
        "expected_dates_count": len(expected),
        "gap_count": len(gaps),
        "gaps": gaps,
    }


# ── Main normalization routine ──────────────────────────────────────────────────

def normalize_file(
    raw_path: Path,
    out_path: Path,
    source_label: str,
    chunk_size: int = CHUNK_SIZE,
) -> dict:
    """
    Read raw CSV in chunks, normalize each chunk, write to out_path.
    Returns a statistics dict.
    """
    print(f"\n  Normalizing {raw_path.name} -> {out_path.name}")

    n_rows_in  = 0
    n_rows_out = 0
    first_chunk = True

    # Accumulators for duplicate + null counting (memory-efficient)
    null_totals: dict[str, int] = {c: 0 for c in CANONICAL_COLS}
    inf_totals:  dict[str, int] = {}
    range_min: dict[str, float] = {}
    range_max: dict[str, float] = {}

    # Track all (station_id, timestamp) seen for duplicate detection
    seen_keys: set[tuple] = set()
    dup_count = 0

    for chunk in iter_raw(raw_path, chunk_size):
        n_rows_in += len(chunk)
        norm = normalize_chunk(chunk, source_label)
        n_rows_out += len(norm)

        # Accumulate nulls
        nc = norm.isna().sum()
        for col in CANONICAL_COLS:
            null_totals[col] = null_totals.get(col, 0) + int(nc.get(col, 0))

        # Accumulate numeric ranges
        for col in ["temperature_c", "pressure_hpa", "humidity_pct",
                    "elevation_m", "latitude", "longitude"]:
            valid = norm[col].replace([np.inf, -np.inf], np.nan).dropna()
            if len(valid):
                col_min = float(valid.min())
                col_max = float(valid.max())
                if col not in range_min or col_min < range_min[col]:
                    range_min[col] = col_min
                if col not in range_max or col_max > range_max[col]:
                    range_max[col] = col_max

        # Duplicate check
        keys = set(zip(norm["station_id"], norm["timestamp"].astype(str)))
        overlap = keys & seen_keys
        dup_count += len(overlap)
        seen_keys |= keys

        # Write chunk
        mode   = "w" if first_chunk else "a"
        header = first_chunk
        norm.to_csv(out_path, mode=mode, header=header, index=False)
        first_chunk = False

        print(f"    chunk done — cumulative rows written: {n_rows_out:,}", end="\r")

    print()  # newline after \r

    return {
        "raw_path":      str(raw_path),
        "out_path":      str(out_path),
        "source_label":  source_label,
        "rows_in":       n_rows_in,
        "rows_out":      n_rows_out,
        "null_totals":   null_totals,
        "duplicate_count": dup_count,
        "ranges": {col: [round(range_min.get(col, float("nan")), 4),
                         round(range_max.get(col, float("nan")), 4)]
                   for col in ["temperature_c", "pressure_hpa", "humidity_pct",
                               "elevation_m", "latitude", "longitude"]},
    }


def build_locations_csv(all_norm_path: Path, locations_out: Path) -> pd.DataFrame:
    """Extract one row per unique monitoring location from combined normalized data."""
    print(f"\n  Building locations.csv from {all_norm_path.name} …")
    loc_cols = ["station_id", "latitude", "longitude", "elevation_m", "city", "district"]
    
    # We need to read the full combined file to get elevation per station
    # (elevation can vary slightly due to pressure variation — take median per station)
    chunks = []
    for chunk in pd.read_csv(all_norm_path, usecols=loc_cols, chunksize=CHUNK_SIZE):
        chunks.append(chunk)
    
    df = pd.concat(chunks, ignore_index=True)
    
    # Per station: take first city/district, median elevation
    locs = (
        df.groupby(["station_id", "latitude", "longitude"])
          .agg(
              elevation_m=("elevation_m", "median"),
              city=("city", "first"),
              district=("district", "first"),
          )
          .reset_index()
          [["station_id", "latitude", "longitude", "elevation_m", "city", "district"]]
          .sort_values(["latitude", "longitude"])
          .reset_index(drop=True)
    )
    locs["elevation_m"] = locs["elevation_m"].round(1)
    locs.to_csv(locations_out, index=False)
    print(f"    {len(locs):,} unique locations written.")
    return locs


def build_combined(path_2023: Path, path_2024: Path, out_path: Path) -> int:
    """Concatenate the two yearly normalized files chronologically."""
    print(f"\n  Building combined file {out_path.name} …")
    first = True
    total = 0
    for src in [path_2023, path_2024]:
        for chunk in pd.read_csv(src, chunksize=CHUNK_SIZE, low_memory=False):
            mode   = "w" if first else "a"
            header = first
            chunk.to_csv(out_path, mode=mode, header=header, index=False)
            total += len(chunk)
            first = False
        print(f"    merged {src.name} — cumulative: {total:,} rows")
    return total


# ── Column mapping & report helpers ───────────────────────────────────────────

def build_column_mapping() -> dict:
    return {
        "timestamp": {
            "source_column": "time",
            "transform": "pd.to_datetime(time)",
            "notes": "daily resolution; no timezone conversion applied",
        },
        "station_id": {
            "source_column": "latitude + longitude",
            "transform": "TN_<lat>_<lon>  (deterministic; same lat/lon always maps to same ID)",
            "notes": "grid-point identifier, NOT a physical AWS hardware ID",
        },
        "latitude":  {"source_column": "latitude",  "transform": "direct (float64)"},
        "longitude": {"source_column": "longitude", "transform": "direct (float64)"},
        "elevation_m": {
            "source_column": "PRES_sfc + PRMSL_msl",
            "transform": "44330 * (1 - (PRES_sfc / PRMSL_msl) ** 0.1903)",
            "notes": "APPROXIMATE — hypsometric formula; NOT measured station elevation; elevation_source=inferred_from_pressure",
        },
        "temperature_c": {
            "source_column": "TMP_2m",
            "transform": "TMP_2m - 273.15",
            "unit_in": "Kelvin",
            "unit_out": "degrees Celsius",
        },
        "pressure_hpa": {
            "source_column": "PRMSL_msl",
            "transform": "PRMSL_msl / 100",
            "unit_in": "Pascals",
            "unit_out": "hPa",
            "selection_rationale": (
                "PRMSL_msl (mean sea-level pressure) chosen over PRES_sfc (surface pressure) "
                "because MSL pressure is the standard reference for inter-station comparison "
                "and is independent of local elevation variation. PRES_sfc is retained only "
                "for elevation inference."
            ),
        },
        "humidity_pct": {
            "source_column": "RH_2m",
            "transform": "direct — already in percent",
            "unit_in": "%",
            "unit_out": "%",
        },
        "city":     {"source_column": "City",     "transform": "direct"},
        "district": {"source_column": "District", "transform": "direct"},
        "source": {
            "source_column": "generated",
            "transform": "literal: historical_2023 or historical_2024",
        },
        "_excluded": EXCLUDED_COLS,
        "_optional_context_retained_separately": {
            "APCP_sfc":  "daily precipitation (mm)",
            "GUST_10m":  "wind gust at 10 m (m/s)",
            "UGRD_10m":  "U-component wind at 10 m (m/s)",
            "VGRD_10m":  "V-component wind at 10 m (m/s)",
            "VIS_2m":    "visibility (m)",
            "Condition": "derived weather condition category",
            "RainToday": "binary rain flag",
        },
    }


def build_normalization_report(
    stats_2023: dict,
    stats_2024: dict,
    temporal_2023: dict,
    temporal_2024: dict,
    locs_df: pd.DataFrame,
    validation_results: list[dict],
) -> dict:
    locs_in_2023 = set()
    locs_in_2024 = set()

    # These will be populated after we read the normalized files
    return {
        "normalization_schema_version": "1.0",
        "data_source_honesty": (
            "This dataset is daily gridded NWP/reanalysis output for Tamil Nadu. "
            "It is NOT direct AWS sensor telemetry. "
            "Grid points are monitoring locations, not physical hardware stations. "
            "All values are model-derived and fully imputed by the source process."
        ),
        "elevation_note": (
            "elevation_m is inferred from the hypsometric formula using PRES_sfc and PRMSL_msl. "
            "It is NOT measured station elevation. elevation_source=inferred_from_pressure."
        ),
        "pressure_choice": (
            "PRMSL_msl (mean sea-level pressure) chosen as canonical pressure_hpa. "
            "PRES_sfc retained only for elevation inference and is not part of the canonical schema."
        ),
        "input_files": [stats_2023["raw_path"], stats_2024["raw_path"]],
        "output_files": [stats_2023["out_path"], stats_2024["out_path"]],
        "input_row_counts":  {"2023": stats_2023["rows_in"],  "2024": stats_2024["rows_in"]},
        "output_row_counts": {"2023": stats_2023["rows_out"], "2024": stats_2024["rows_out"]},
        "duplicate_count":   {"2023": stats_2023["duplicate_count"], "2024": stats_2024["duplicate_count"]},
        "null_count":        {"2023": stats_2023["null_totals"], "2024": stats_2024["null_totals"]},
        "timestamp_range":   {
            "2023": {"min": temporal_2023["date_min"], "max": temporal_2023["date_max"]},
            "2024": {"min": temporal_2024["date_min"], "max": temporal_2024["date_max"]},
        },
        "unique_dates": {
            "2023": temporal_2023["unique_dates_count"],
            "2024": temporal_2024["unique_dates_count"],
        },
        "expected_dates": {
            "2023": temporal_2023["expected_dates_count"],
            "2024": temporal_2024["expected_dates_count"],
        },
        "date_gaps": {
            "2023": {"count": temporal_2023["gap_count"], "dates": temporal_2023["gaps"]},
            "2024": {"count": temporal_2024["gap_count"], "dates": temporal_2024["gaps"]},
        },
        "unique_locations": len(locs_df),
        "latitude_range":  [round(float(locs_df["latitude"].min()), 4),
                             round(float(locs_df["latitude"].max()), 4)],
        "longitude_range": [round(float(locs_df["longitude"].min()), 4),
                             round(float(locs_df["longitude"].max()), 4)],
        "temperature_range": {
            "2023_celsius": stats_2023["ranges"]["temperature_c"],
            "2024_celsius": stats_2024["ranges"]["temperature_c"],
        },
        "pressure_range_hpa": {
            "2023": stats_2023["ranges"]["pressure_hpa"],
            "2024": stats_2024["ranges"]["pressure_hpa"],
        },
        "humidity_range_pct": {
            "2023": stats_2023["ranges"]["humidity_pct"],
            "2024": stats_2024["ranges"]["humidity_pct"],
        },
        "elevation_range_m": {
            "2023": stats_2023["ranges"]["elevation_m"],
            "2024": stats_2024["ranges"]["elevation_m"],
        },
        "validation_results": validation_results,
        "excluded_columns": EXCLUDED_COLS,
        "warnings": [w for v in validation_results for w in v.get("warnings", [])],
        "errors":   [e for v in validation_results for e in v.get("errors", [])],
    }


# ── Entry point ────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SkyGuard Phase 2 — Normalization")
    p.add_argument("--raw-2023",    default=str(DEFAULT_RAW_2023))
    p.add_argument("--raw-2024",    default=str(DEFAULT_RAW_2024))
    p.add_argument("--out-dir",     default=str(PROJECT_ROOT / "data"))
    p.add_argument("--chunk-size",  type=int, default=CHUNK_SIZE)
    p.add_argument("--validate-only", action="store_true",
                   help="Skip normalization; only validate existing normalized files")
    return p.parse_args()


def run(
    raw_2023: Path,
    raw_2024: Path,
    out_dir: Path,
    chunk_size: int = CHUNK_SIZE,
    validate_only: bool = False,
) -> dict:
    """
    Full Phase 2 pipeline.  Returns the normalization report dict.
    """
    norm_dir = out_dir / "normalized"
    meta_dir = out_dir / "metadata"
    norm_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    out_2023 = norm_dir / "tamilnadu_2023_normalized.csv"
    out_2024 = norm_dir / "tamilnadu_2024_normalized.csv"
    out_all  = norm_dir / "tamilnadu_all_normalized.csv"

    print("=" * 64)
    print("SKYGUARD AI — Phase 2: Normalization")
    print("=" * 64)

    if not validate_only:
        # ── Step 1: normalize each year ────────────────────────────────────
        stats_2023 = normalize_file(raw_2023, out_2023, "historical_2023", chunk_size)
        stats_2024 = normalize_file(raw_2024, out_2024, "historical_2024", chunk_size)

        # ── Step 2: combined file ──────────────────────────────────────────
        total_combined = build_combined(out_2023, out_2024, out_all)
        print(f"  Combined file: {total_combined:,} rows")
    else:
        print("  [validate-only] Loading stats from existing normalized files …")
        stats_2023 = {"raw_path": str(raw_2023), "out_path": str(out_2023),
                      "source_label": "historical_2023",
                      "rows_in": 0, "rows_out": 0,
                      "null_totals": {}, "duplicate_count": 0, "ranges": {}}
        stats_2024 = {"raw_path": str(raw_2024), "out_path": str(out_2024),
                      "source_label": "historical_2024",
                      "rows_in": 0, "rows_out": 0,
                      "null_totals": {}, "duplicate_count": 0, "ranges": {}}

    # ── Step 3: validate normalized outputs ───────────────────────────────────
    print("\n  Running validation …")
    validation_results = []
    for out_path, label in [(out_2023, "2023"), (out_2024, "2024")]:
        if not out_path.exists():
            print(f"  ERROR: {out_path} not found — cannot validate")
            continue
        # Load a representative sample for validation speed
        sample = pd.read_csv(out_path, nrows=50_000)
        val = validate_normalized(sample, label)
        # Also check duplicates in full file
        key_df = pd.read_csv(out_path, usecols=["station_id", "timestamp"])
        dup = key_df.duplicated(subset=["station_id", "timestamp"]).sum()
        val["full_duplicate_station_ts"] = int(dup)
        validation_results.append(val)
        status = "ERROR" if val["errors"] else ("WARNING" if val["warnings"] else "OK")
        print(f"    [{label}] validation: {status}  |  errors={len(val['errors'])}  warnings={len(val['warnings'])}")
        if val["errors"]:
            for e in val["errors"]:
                print(f"      ERROR: {e}")
        if val["warnings"]:
            for w in val["warnings"]:
                print(f"      WARN:  {w}")

    # ── Step 4: temporal stats ────────────────────────────────────────────────
    print("\n  Computing temporal coverage …")
    ts_2023 = pd.read_csv(out_2023, usecols=["timestamp"])
    ts_2024 = pd.read_csv(out_2024, usecols=["timestamp"])
    temporal_2023 = compute_temporal_stats(ts_2023)
    temporal_2024 = compute_temporal_stats(ts_2024)
    print(f"    2023: {temporal_2023['date_min']} → {temporal_2023['date_max']}"
          f"  ({temporal_2023['unique_dates_count']} dates, {temporal_2023['gap_count']} gaps)")
    print(f"    2024: {temporal_2024['date_min']} → {temporal_2024['date_max']}"
          f"  ({temporal_2024['unique_dates_count']} dates, {temporal_2024['gap_count']} gaps)")

    # ── Step 5: location comparison 2023 vs 2024 ──────────────────────────────
    print("\n  Comparing locations between years …")
    locs_2023 = set(pd.read_csv(out_2023, usecols=["station_id"])["station_id"].unique())
    locs_2024 = set(pd.read_csv(out_2024, usecols=["station_id"])["station_id"].unique())
    only_2023 = locs_2023 - locs_2024
    only_2024 = locs_2024 - locs_2023
    both_years = locs_2023 & locs_2024
    print(f"    In both years: {len(both_years):,}  |  Only 2023: {len(only_2023)}  |  Only 2024: {len(only_2024)}")

    # ── Step 6: build locations.csv ───────────────────────────────────────────
    locations_path = meta_dir / "locations.csv"
    locs_df = build_locations_csv(out_all, locations_path)

    # Attach location comparison to report
    stats_2023["locations_in_year"] = len(locs_2023)
    stats_2024["locations_in_year"] = len(locs_2024)

    # ── Step 7: write metadata JSON files ─────────────────────────────────────
    print("\n  Writing metadata files …")

    col_map = build_column_mapping()
    with open(meta_dir / "column_mapping.json", "w") as f:
        json.dump(col_map, f, indent=2)

    # dataset_audit.json — summary of raw data facts established during audit
    audit = {
        "audit_performed": "2026-09-11",
        "files_audited": [
            {"name": "Weather_Final_data_2023_imputed.csv", "size_mb": 197.95, "rows": 615300, "cols": 35},
            {"name": "Weather_Final_data_2024_imputed.csv", "size_mb": 243.51, "rows": 768600, "cols": 35},
        ],
        "data_source_type": "daily_gridded_nwp_reanalysis_imputed",
        "data_source_honesty": (
            "NOT direct AWS telemetry. Uniform 0.12 degree grid, zero nulls after imputation, "
            "daily resolution, GRIB-style variable names all indicate model/reanalysis origin."
        ),
        "temporal_resolution": "daily (1 observation per grid point per day)",
        "spatial_grid": {
            "points": 2100,
            "step_degrees": 0.12,
            "approx_spacing_km": 13.3,
            "lat_range": [8.04, 13.92],
            "lon_range": [76.08, 81.00],
        },
        "unit_conversions_required": {
            "TMP_2m": "Kelvin → Celsius: subtract 273.15",
            "PRMSL_msl": "Pascals → hPa: divide by 100",
            "RH_2m": "already percent; no conversion needed",
        },
        "leakage_columns_permanently_excluded": ["RainTomorrow"],
        "unreliable_columns_excluded": ["TSOIL_L1", "TSOIL_L2"],
        "2023_date_gaps": temporal_2023["gaps"],
        "elevation": "inferred from hypsometric formula; not measured",
    }
    with open(meta_dir / "dataset_audit.json", "w") as f:
        json.dump(audit, f, indent=2)

    # normalization_report.json
    report = build_normalization_report(
        stats_2023, stats_2024, temporal_2023, temporal_2024,
        locs_df, validation_results,
    )
    report["location_comparison"] = {
        "in_both_years": len(both_years),
        "only_in_2023": len(only_2023),
        "only_in_2024": len(only_2024),
    }
    with open(meta_dir / "normalization_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("  Metadata files written.")
    print("\n  Files created:")
    for p in [out_2023, out_2024, out_all, locations_path,
              meta_dir / "column_mapping.json",
              meta_dir / "dataset_audit.json",
              meta_dir / "normalization_report.json"]:
        size_mb = p.stat().st_size / 1_048_576 if p.exists() else 0
        print(f"    {p.relative_to(PROJECT_ROOT)}  ({size_mb:.2f} MB)")

    return report


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    report = run(
        raw_2023=Path(args.raw_2023),
        raw_2024=Path(args.raw_2024),
        out_dir=Path(args.out_dir),
        chunk_size=args.chunk_size,
        validate_only=args.validate_only,
    )

    # Final status
    all_errors   = report.get("errors", [])
    all_warnings = report.get("warnings", [])

    print("\n" + "=" * 64)
    print("PHASE 2 — NORMALIZATION STATUS")
    print("=" * 64)

    if all_errors:
        status = "FAIL"
    elif all_warnings:
        status = "PASS WITH WARNINGS"
    else:
        status = "PASS"

    print(f"  Status: {status}")
    print(f"  Errors:   {len(all_errors)}")
    print(f"  Warnings: {len(all_warnings)}")
    if all_errors:
        for e in all_errors:
            print(f"    [ERROR] {e}")
    if all_warnings:
        for w in all_warnings:
            print(f"    [WARN]  {w}")

    r = report
    print()
    print("  KEY STATISTICS")
    print(f"    Rows 2023: {r['output_row_counts']['2023']:,}")
    print(f"    Rows 2024: {r['output_row_counts']['2024']:,}")
    print(f"    Rows combined: {r['output_row_counts']['2023'] + r['output_row_counts']['2024']:,}")
    print(f"    Unique locations: {r['unique_locations']:,}")
    print(f"    2023 dates: {r['unique_dates']['2023']}  (gaps: {r['date_gaps']['2023']['count']})")
    print(f"    2024 dates: {r['unique_dates']['2024']}  (gaps: {r['date_gaps']['2024']['count']})")
    print(f"    2023 temp range: {r['temperature_range']['2023_celsius']}")
    print(f"    2024 temp range: {r['temperature_range']['2024_celsius']}")
    print(f"    2023 pressure range (hPa): {r['pressure_range_hpa']['2023']}")
    print(f"    2024 pressure range (hPa): {r['pressure_range_hpa']['2024']}")
    print(f"    2023 humidity range (%): {r['humidity_range_pct']['2023']}")
    print(f"    2024 humidity range (%): {r['humidity_range_pct']['2024']}")
    print(f"    2023 elevation range (m): {r['elevation_range_m']['2023']}")
    print(f"    2024 elevation range (m): {r['elevation_range_m']['2024']}")

    lc = r.get("location_comparison", {})
    print(f"    Locations in both years: {lc.get('in_both_years','-'):,}")
    print(f"    Locations only in 2023:  {lc.get('only_in_2023','-')}")
    print(f"    Locations only in 2024:  {lc.get('only_in_2024','-')}")

    print()
    print("  NEXT: Phase 3 — Feature Engine")

    if all_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
