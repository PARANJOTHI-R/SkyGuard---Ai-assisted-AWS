"""
SkyGuard AI — Phase 2: Data Loader
====================================
Provides standardized access to the normalized canonical dataset
for all downstream SkyGuard phases (Feature Engine, Detectors, etc.).

All downstream modules MUST consume the canonical schema via this loader.
They must NOT read raw CSV columns (TMP_2m, RH_2m, PRMSL_msl, etc.) directly.

Canonical schema consumed
--------------------------
    timestamp       datetime64[ns]
    station_id      object (str)
    latitude        float64
    longitude       float64
    elevation_m     float64
    temperature_c   float64
    pressure_hpa    float64
    humidity_pct    float64
    city            object (str)
    district        object (str)
    source          object (str)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

# ── Paths (relative to project root) ─────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_NORM_DIR     = _PROJECT_ROOT / "data" / "normalized"
_META_DIR     = _PROJECT_ROOT / "data" / "metadata"

FILE_2023 = _NORM_DIR / "tamilnadu_2023_normalized.csv"
FILE_2024 = _NORM_DIR / "tamilnadu_2024_normalized.csv"
FILE_ALL  = _NORM_DIR / "tamilnadu_all_normalized.csv"
LOCATIONS_CSV = _META_DIR / "locations.csv"

# ── Canonical dtypes ──────────────────────────────────────────────────────────
CANONICAL_DTYPES = {
    "station_id":    "object",
    "latitude":      "float64",
    "longitude":     "float64",
    "elevation_m":   "float64",
    "temperature_c": "float64",
    "pressure_hpa":  "float64",
    "humidity_pct":  "float64",
    "city":          "object",
    "district":      "object",
    "source":        "object",
}

CANONICAL_COLS = list(CANONICAL_DTYPES.keys()) + ["timestamp"]

# ── Public API ────────────────────────────────────────────────────────────────

def _resolve_normalized_path(csv_path: Path) -> Path:
    """Return CSV path if present, otherwise lossless Parquet fallback."""
    if csv_path.exists():
        return csv_path
    parquet_path = csv_path.with_suffix(".parquet")
    if parquet_path.exists():
        return parquet_path
    raise FileNotFoundError(
        f"Normalized file not found: {csv_path} (or {parquet_path})\n"
        "Run Phase 2 normalization first:  python src/normalize.py"
    )


def load_normalized(
    year: Optional[int] = None,
    stations: Optional[list[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    chunk_size: Optional[int] = None,
) -> pd.DataFrame | Iterator[pd.DataFrame]:
    """
    Load the normalized canonical dataset.

    Parameters
    ----------
    year : int, optional
        2023 or 2024.  If None, loads the combined file (both years).
    stations : list[str], optional
        Filter to specific station_ids.
    start_date, end_date : str, optional
        ISO date strings e.g. "2023-06-01".
    chunk_size : int, optional
        If set, returns an iterator of DataFrames instead of one big frame.

    Returns
    -------
    pd.DataFrame or Iterator[pd.DataFrame]
    """
    if year == 2023:
        path = FILE_2023
    elif year == 2024:
        path = FILE_2024
    elif year is None:
        path = FILE_ALL
    else:
        raise ValueError(f"year must be 2023, 2024, or None — got {year}")

    resolved = _resolve_normalized_path(path)
    parse_dates = ["timestamp"]

    if resolved.suffix.lower() == ".parquet":
        if chunk_size:
            import pyarrow.parquet as pq
            def _iter_parquet():
                pf = pq.ParquetFile(resolved)
                for batch in pf.iter_batches(batch_size=chunk_size):
                    chunk = batch.to_pandas()
                    chunk["timestamp"] = pd.to_datetime(chunk["timestamp"])
                    chunk = _apply_filters(chunk, stations, start_date, end_date)
                    if len(chunk):
                        yield chunk
            return _iter_parquet()

        df = pd.read_parquet(resolved)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return _apply_filters(df, stations, start_date, end_date)

    if chunk_size:
        def _iter():
            for chunk in pd.read_csv(
                resolved,
                dtype=CANONICAL_DTYPES,
                parse_dates=parse_dates,
                chunksize=chunk_size,
            ):
                chunk = _apply_filters(chunk, stations, start_date, end_date)
                if len(chunk):
                    yield chunk
        return _iter()

    df = pd.read_csv(resolved, dtype=CANONICAL_DTYPES, parse_dates=parse_dates)
    return _apply_filters(df, stations, start_date, end_date)


def _apply_filters(
    df: pd.DataFrame,
    stations: Optional[list[str]],
    start_date: Optional[str],
    end_date: Optional[str],
) -> pd.DataFrame:
    if stations:
        df = df[df["station_id"].isin(stations)]
    if start_date:
        df = df[df["timestamp"] >= pd.Timestamp(start_date)]
    if end_date:
        df = df[df["timestamp"] <= pd.Timestamp(end_date)]
    return df


def load_locations() -> pd.DataFrame:
    """Load the locations reference table (one row per unique monitoring location)."""
    if not LOCATIONS_CSV.exists():
        raise FileNotFoundError(
            f"locations.csv not found: {LOCATIONS_CSV}\n"
            "Run Phase 2 normalization first:  python src/normalize.py"
        )
    return pd.read_csv(LOCATIONS_CSV, dtype={
        "station_id": "object",
        "latitude":   "float64",
        "longitude":  "float64",
        "elevation_m": "float64",
        "city":       "object",
        "district":   "object",
    })


def get_station_ids(year: Optional[int] = None) -> list[str]:
    """Return list of all unique station IDs."""
    df = load_normalized(year=year)
    return sorted(df["station_id"].unique().tolist())


def load_station_history(
    station_id: str,
    year: Optional[int] = None,
    variables: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Return the full chronological time-series for one monitoring location.

    Parameters
    ----------
    station_id : str  e.g. "TN_11.1_77.3"
    year : int | None
    variables : list[str], optional — subset of canonical columns

    Returns
    -------
    pd.DataFrame  sorted by timestamp, indexed by timestamp
    """
    df = load_normalized(year=year, stations=[station_id])
    df = df.sort_values("timestamp").reset_index(drop=True)
    if variables:
        keep = ["timestamp", "station_id"] + [v for v in variables if v in df.columns]
        df = df[keep]
    return df


def chronological_split(
    df: pd.DataFrame,
    val_start: str = "2024-01-01",
    test_start: str = "2024-07-01",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the combined dataset chronologically.

    Default split (based on audit findings):
        train   — all 2023 data (historical baseline)
        val     — 2024 Q1–Q2  (threshold tuning)
        test    — 2024 Q3–Q4  (final evaluation + fault injection)

    NO random mixing.  NO future data leaks into train.

    Returns
    -------
    (train_df, val_df, test_df)
    """
    train = df[df["timestamp"] <  pd.Timestamp(val_start)].copy()
    val   = df[(df["timestamp"] >= pd.Timestamp(val_start)) &
               (df["timestamp"] <  pd.Timestamp(test_start))].copy()
    test  = df[df["timestamp"] >= pd.Timestamp(test_start)].copy()
    return train, val, test


# ── Quick self-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("SkyGuard Data Loader — self-test")
    try:
        locs = load_locations()
        print(f"  Locations: {len(locs):,} unique grid points")
        print(f"  Sample:\n{locs.head(3).to_string()}")

        print("\n  Loading 2023 sample (first 5 rows) …")
        df23 = load_normalized(year=2023)
        print(f"  Shape: {df23.shape}")
        print(f"  Columns: {list(df23.columns)}")
        print(f"  Head:\n{df23.head(3).to_string()}")

        print("\n  Chronological split …")
        df_all = load_normalized()
        train, val, test = chronological_split(df_all)
        print(f"  Train: {len(train):,} rows  ({train.timestamp.min().date()} to {train.timestamp.max().date()})")
        print(f"  Val:   {len(val):,} rows  ({val.timestamp.min().date()} to {val.timestamp.max().date()})")
        print(f"  Test:  {len(test):,} rows  ({test.timestamp.min().date()} to {test.timestamp.max().date()})")

        print("\n  data_loader.py OK")
    except FileNotFoundError as e:
        print(f"  {e}")
