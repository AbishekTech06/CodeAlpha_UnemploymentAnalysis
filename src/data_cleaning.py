"""Dataset loading, cleaning, and preprocessing utilities for Unemployment Analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATASET_PATH = PROJECT_ROOT / "dataset" / "Unemployment_Rate_upto_11_2020.csv"
CLEANED_DATASET_PATH = PROJECT_ROOT / "dataset" / "cleaned_unemployment.csv"


def _classify_covid_phase(month: int) -> str:
    """Group 2020 months into Pre-Lockdown, Lockdown Shock, and Recovery phases."""
    if month <= 3:
        return "Pre-Lockdown (Jan-Mar)"
    if month <= 5:
        return "Lockdown Shock (Apr-May)"
    return "Post-Lockdown Recovery (Jun-Oct)"


def load_raw_unemployment_data(csv_path: Path | str = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load the raw unemployment CSV file from disk."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw unemployment dataset not found at: {path}")
    return pd.read_csv(path)


def clean_unemployment_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names, fix swapped coordinates, parse dates, and add time features."""
    if raw_df.empty:
        raise ValueError("Input DataFrame is empty.")

    df = raw_df.copy()

    # 1. Strip whitespace from column headers
    df.columns = [col.strip() for col in df.columns]

    # 2. Rename columns to clear, consistent names
    # Note: In the source Kaggle CSV, 'longitude' holds India's latitude (~8-37 N)
    # and 'latitude' holds India's longitude (~68-97 E), so we correct that swap.
    rename_map = {
        "Region": "State",
        "Region.1": "Region",
        "Estimated Unemployment Rate (%)": "Unemployment_Rate",
        "Estimated Employed": "Estimated_Employed",
        "Estimated Labour Participation Rate (%)": "Labour_Participation_Rate",
        "longitude": "Latitude",
        "latitude": "Longitude",
    }
    df = df.rename(columns=rename_map)

    required = {
        "State",
        "Date",
        "Frequency",
        "Unemployment_Rate",
        "Estimated_Employed",
        "Labour_Participation_Rate",
        "Region",
    }
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset missing required columns after renaming: {missing_cols}")

    # 3. Trim extra whitespace inside string columns
    for col in ("State", "Date", "Frequency", "Region"):
        df[col] = df[col].astype(str).str.strip()

    # 4. Parse dates and enforce numeric dtypes
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    numeric_cols = [
        "Unemployment_Rate",
        "Estimated_Employed",
        "Labour_Participation_Rate",
        "Latitude",
        "Longitude",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5. Drop rows with missing critical values and deduplicate if any exist
    df = df.dropna(subset=["State", "Region", "Date", "Unemployment_Rate"]).copy()
    df = df.drop_duplicates().copy()

    # 6. Sort chronologically and add beginner-friendly time features
    df = df.sort_values(["Date", "State"]).reset_index(drop=True)
    df["Year"] = df["Date"].dt.year.astype(int)
    df["Month"] = df["Date"].dt.month.astype(int)
    df["Month_Name"] = df["Date"].dt.strftime("%b %Y")
    df["COVID_Phase"] = df["Month"].map(_classify_covid_phase)

    # Compute estimated labour force size using NumPy for downstream analysis
    df["Estimated_Labour_Force"] = np.round(
        df["Estimated_Employed"]
        / np.clip(1.0 - (df["Unemployment_Rate"] / 100.0), 1e-6, 1.0)
    ).astype("int64")

    return df


def summarize_data_quality(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict[str, Any]:
    """Return a clean summary of raw vs. cleaned dataset quality metrics."""
    return {
        "raw_shape": [int(raw_df.shape[0]), int(raw_df.shape[1])],
        "clean_shape": [int(clean_df.shape[0]), int(clean_df.shape[1])],
        "missing_values_raw": int(raw_df.isna().sum().sum()),
        "missing_values_clean": int(clean_df.isna().sum().sum()),
        "duplicate_rows_raw": int(raw_df.duplicated().sum()),
        "duplicate_rows_clean": int(clean_df.duplicated().sum()),
        "num_states": int(clean_df["State"].nunique()),
        "num_regions": int(clean_df["Region"].nunique()),
        "regions": sorted(clean_df["Region"].unique().tolist()),
        "date_start": clean_df["Date"].min().strftime("%Y-%m-%d"),
        "date_end": clean_df["Date"].max().strftime("%Y-%m-%d"),
        "num_months": int(clean_df["Month_Name"].nunique()),
    }


def run_cleaning(
    raw_path: Path | str = RAW_DATASET_PATH,
    output_path: Path | str = CLEANED_DATASET_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, clean, save cleaned CSV, and return cleaned DataFrame + quality report."""
    raw_df = load_raw_unemployment_data(raw_path)
    clean_df = clean_unemployment_data(raw_df)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out, index=False)
    quality = summarize_data_quality(raw_df, clean_df)
    return clean_df, quality


if __name__ == "__main__":
    cleaned, report = run_cleaning()
    print("Data Cleaning Summary")
    print("=" * 40)
    print(f"Raw shape:   {report['raw_shape']}")
    print(f"Clean shape: {report['clean_shape']}")
    print(f"Missing values (clean): {report['missing_values_clean']}")
    print(f"States covered:  {report['num_states']}")
    print(f"Regions covered: {report['regions']}")
    print(f"Date range:      {report['date_start']} to {report['date_end']}")
    print(f"Saved cleaned dataset to: {CLEANED_DATASET_PATH}")
