"""Automated tests for CodeAlpha Unemployment Analysis project."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.analysis import (
    compute_monthly_trend,
    compute_regional_comparison,
    compute_state_summary,
    run_analysis,
)
from src.data_cleaning import (
    RAW_DATASET_PATH,
    clean_unemployment_data,
    load_raw_unemployment_data,
)


def test_raw_dataset_loads_and_cleans_properly() -> None:
    """Verify raw CSV loads and cleaning normalizes columns, dates, and coordinates."""
    raw_df = load_raw_unemployment_data(RAW_DATASET_PATH)
    assert raw_df.shape == (267, 9)

    clean_df = clean_unemployment_data(raw_df)
    assert clean_df.shape[0] == 267
    assert int(clean_df.isna().sum().sum()) == 0
    assert pd.api.types.is_datetime64_any_dtype(clean_df["Date"])
    assert {"State", "Region", "Unemployment_Rate", "COVID_Phase", "Latitude", "Longitude"}.issubset(
        clean_df.columns
    )
    # India latitudes lie roughly between 6 and 38 N; longitudes between 68 and 98 E
    assert clean_df["Latitude"].between(6, 38).all()
    assert clean_df["Longitude"].between(68, 98).all()


def test_time_trend_and_regional_aggregations() -> None:
    """Verify monthly trend and regional comparison calculations match dataset."""
    clean_df = clean_unemployment_data(load_raw_unemployment_data(RAW_DATASET_PATH))

    monthly = compute_monthly_trend(clean_df)
    assert len(monthly) == 10
    peak_month = monthly.loc[monthly["Mean_Unemployment_Rate"].idxmax(), "Month_Name"]
    assert peak_month == "May 2020"

    regional = compute_regional_comparison(clean_df)
    assert len(regional) == 5
    assert regional.iloc[0]["Region"] == "North"

    states = compute_state_summary(clean_df)
    assert len(states) == 27


def test_full_analysis_generates_charts_and_metrics(tmp_path: Path) -> None:
    """Run full pipeline into temp dir and verify CSVs, JSON, and 6 PNG charts."""
    cleaned_csv = tmp_path / "cleaned.csv"
    results_dir = tmp_path / "results"

    summary = run_analysis(
        raw_path=RAW_DATASET_PATH,
        cleaned_path=cleaned_csv,
        results_dir=results_dir,
    )

    assert cleaned_csv.exists()
    assert summary["overall_mean_unemployment_rate"] == 12.24

    expected_files = [
        "summary_metrics.json",
        "monthly_trend.csv",
        "regional_comparison.csv",
        "state_summary.csv",
        "01_monthly_unemployment_trend.png",
        "02_regional_unemployment_comparison.png",
        "03_state_average_unemployment.png",
        "04_covid_lockdown_impact_by_region.png",
        "05_state_month_heatmap.png",
        "06_unemployment_vs_labour_participation.png",
    ]
    for fname in expected_files:
        fpath = results_dir / fname
        assert fpath.exists(), f"Missing expected artifact: {fname}"
        assert fpath.stat().st_size > 0

    with (results_dir / "summary_metrics.json").open("r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["peak_month"]["month"] == "May 2020"
