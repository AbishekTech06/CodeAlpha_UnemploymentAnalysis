"""Time-trend, regional comparison, and visualization module for Unemployment Analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_cleaning import (
    CLEANED_DATASET_PATH,
    PROJECT_ROOT,
    RAW_DATASET_PATH,
    run_cleaning,
)

RESULTS_DIR = PROJECT_ROOT / "results"

PHASE_ORDER = [
    "Pre-Lockdown (Jan-Mar)",
    "Lockdown Shock (Apr-May)",
    "Post-Lockdown Recovery (Jun-Oct)",
]


def _setup_style() -> None:
    """Configure clean, consistent Matplotlib & Seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.titleweight"] = "bold"


def compute_monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly national average, median, and peak unemployment statistics."""
    monthly = (
        df.groupby(["Date", "Month_Name"], as_index=False)
        .agg(
            Mean_Unemployment_Rate=("Unemployment_Rate", "mean"),
            Median_Unemployment_Rate=("Unemployment_Rate", "median"),
            Max_Unemployment_Rate=("Unemployment_Rate", "max"),
            Mean_Labour_Participation=("Labour_Participation_Rate", "mean"),
            Total_Estimated_Employed=("Estimated_Employed", "sum"),
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )
    return monthly.round(2)


def compute_regional_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Compare unemployment and labour participation across macro-regions."""
    regional = (
        df.groupby("Region", as_index=False)
        .agg(
            Observations=("Unemployment_Rate", "count"),
            States_Count=("State", "nunique"),
            Mean_Unemployment_Rate=("Unemployment_Rate", "mean"),
            Median_Unemployment_Rate=("Unemployment_Rate", "median"),
            Max_Unemployment_Rate=("Unemployment_Rate", "max"),
            Mean_Labour_Participation=("Labour_Participation_Rate", "mean"),
        )
        .sort_values("Mean_Unemployment_Rate", ascending=False)
        .reset_index(drop=True)
    )
    return regional.round(2)


def compute_state_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize average and peak unemployment rate for every state."""
    state_df = (
        df.groupby(["State", "Region"], as_index=False)
        .agg(
            Observations=("Unemployment_Rate", "count"),
            Mean_Unemployment_Rate=("Unemployment_Rate", "mean"),
            Max_Unemployment_Rate=("Unemployment_Rate", "max"),
            Min_Unemployment_Rate=("Unemployment_Rate", "min"),
            Mean_Labour_Participation=("Labour_Participation_Rate", "mean"),
        )
        .sort_values("Mean_Unemployment_Rate", ascending=False)
        .reset_index(drop=True)
    )
    return state_df.round(2)


def plot_monthly_trend(monthly_df: pd.DataFrame, output_path: Path) -> Path:
    """Chart 1: Monthly national mean vs median unemployment rate over 2020."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 5.2))

    ax.plot(
        monthly_df["Month_Name"],
        monthly_df["Mean_Unemployment_Rate"],
        marker="o",
        linewidth=2.6,
        color="#e63946",
        label="Mean Unemployment Rate (%)",
    )
    ax.plot(
        monthly_df["Month_Name"],
        monthly_df["Median_Unemployment_Rate"],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#457b9d",
        label="Median Unemployment Rate (%)",
    )

    peak_idx = int(np.argmax(monthly_df["Mean_Unemployment_Rate"].to_numpy()))
    peak_month = monthly_df.loc[peak_idx, "Month_Name"]
    peak_val = monthly_df.loc[peak_idx, "Mean_Unemployment_Rate"]
    ax.annotate(
        f"Lockdown Peak: {peak_val:.2f}% ({peak_month})",
        xy=(peak_idx, peak_val),
        xytext=(peak_idx + 0.4, peak_val + 1.5),
        arrowprops={"arrowstyle": "->", "color": "#1d3557", "lw": 1.3},
        fontsize=9.5,
        fontweight="bold",
        color="#1d3557",
    )

    ax.set_title("Monthly Unemployment Rate Trend in India (Jan - Oct 2020)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.set_ylim(0, max(monthly_df["Mean_Unemployment_Rate"]) * 1.22)
    plt.xticks(rotation=25, ha="right")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_regional_comparison(regional_df: pd.DataFrame, output_path: Path) -> Path:
    """Chart 2: Average unemployment rate comparison across Indian regions."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(8.5, 5))

    sns.barplot(
        data=regional_df,
        x="Region",
        y="Mean_Unemployment_Rate",
        hue="Region",
        palette="viridis",
        legend=False,
        ax=ax,
    )

    for patch in ax.patches:
        val = patch.get_height()
        ax.annotate(
            f"{val:.2f}%",
            (patch.get_x() + patch.get_width() / 2.0, val),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            xytext=(0, 4),
            textcoords="offset points",
        )

    ax.set_title("Average Unemployment Rate by Region (Jan - Oct 2020)")
    ax.set_xlabel("Region")
    ax.set_ylabel("Average Unemployment Rate (%)")
    ax.set_ylim(0, max(regional_df["Mean_Unemployment_Rate"]) * 1.18)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_state_average_unemployment(state_df: pd.DataFrame, output_path: Path) -> Path:
    """Chart 3: Horizontal bar ranking of all states by average unemployment rate."""
    _setup_style()
    ordered = state_df.sort_values("Mean_Unemployment_Rate", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 9))
    bars = ax.barh(
        ordered["State"],
        ordered["Mean_Unemployment_Rate"],
        color="#2a9d8f",
        edgecolor="#1d3557",
        linewidth=0.5,
    )

    for bar in bars:
        width = bar.get_width()
        ax.annotate(
            f"{width:.1f}%",
            (width, bar.get_y() + bar.get_height() / 2.0),
            ha="left",
            va="center",
            fontsize=8.5,
            xytext=(4, 0),
            textcoords="offset points",
        )

    ax.set_title("Average Unemployment Rate Across All 27 States/UTs")
    ax.set_xlabel("Average Unemployment Rate (%)")
    ax.set_ylabel("State / UT")
    ax.set_xlim(0, max(ordered["Mean_Unemployment_Rate"]) * 1.15)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_covid_lockdown_impact_by_region(df: pd.DataFrame, output_path: Path) -> Path:
    """Chart 4: Regional unemployment across Pre-Lockdown, Shock, and Recovery phases."""
    _setup_style()
    phase_df = (
        df.groupby(["Region", "COVID_Phase"], as_index=False)["Unemployment_Rate"]
        .mean()
        .round(2)
    )

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    sns.barplot(
        data=phase_df,
        x="Region",
        y="Unemployment_Rate",
        hue="COVID_Phase",
        hue_order=PHASE_ORDER,
        palette=["#457b9d", "#e63946", "#2a9d8f"],
        ax=ax,
    )

    ax.set_title("COVID-19 Lockdown Impact on Regional Unemployment")
    ax.set_xlabel("Region")
    ax.set_ylabel("Mean Unemployment Rate (%)")
    ax.legend(title="2020 Time Phase", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_state_month_heatmap(df: pd.DataFrame, output_path: Path) -> Path:
    """Chart 5: Heatmap of monthly unemployment rate (%) for every state."""
    _setup_style()
    month_order = (
        df[["Date", "Month_Name"]]
        .drop_duplicates()
        .sort_values("Date")["Month_Name"]
        .tolist()
    )
    pivot = df.pivot_table(
        index="State",
        columns="Month_Name",
        values="Unemployment_Rate",
        aggfunc="mean",
    )[month_order]

    # Order states by overall average unemployment so highest-impact states appear at top
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(12, 9.5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.4,
        cbar_kws={"label": "Unemployment Rate (%)"},
        ax=ax,
    )
    ax.set_title("Monthly Unemployment Rate Heatmap by State (Jan - Oct 2020)")
    ax.set_xlabel("Month")
    ax.set_ylabel("State / UT")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_unemployment_vs_labour_participation(
    df: pd.DataFrame, output_path: Path
) -> Path:
    """Chart 6: Relationship between Labour Participation Rate and Unemployment Rate."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    sns.scatterplot(
        data=df,
        x="Labour_Participation_Rate",
        y="Unemployment_Rate",
        hue="Region",
        style="COVID_Phase",
        style_order=PHASE_ORDER,
        s=75,
        alpha=0.85,
        ax=ax,
    )
    ax.set_title("Unemployment Rate vs. Labour Participation Rate by Region")
    ax.set_xlabel("Estimated Labour Participation Rate (%)")
    ax.set_ylabel("Estimated Unemployment Rate (%)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_analysis(
    raw_path: Path | str = RAW_DATASET_PATH,
    cleaned_path: Path | str = CLEANED_DATASET_PATH,
    results_dir: Path | str = RESULTS_DIR,
) -> dict[str, Any]:
    """Execute full cleaning, trend/regional analysis, CSV/JSON exports, and 6 charts."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, quality_report = run_cleaning(raw_path=raw_path, output_path=cleaned_path)

    monthly_df = compute_monthly_trend(df)
    regional_df = compute_regional_comparison(df)
    state_df = compute_state_summary(df)

    monthly_df.to_csv(out_dir / "monthly_trend.csv", index=False)
    regional_df.to_csv(out_dir / "regional_comparison.csv", index=False)
    state_df.to_csv(out_dir / "state_summary.csv", index=False)

    phase_summary = (
        df.groupby("COVID_Phase")["Unemployment_Rate"]
        .agg(["count", "mean", "median", "max"])
        .reindex(PHASE_ORDER)
        .round(2)
        .to_dict(orient="index")
    )

    peak_row = monthly_df.loc[monthly_df["Mean_Unemployment_Rate"].idxmax()]
    lowest_row = monthly_df.loc[monthly_df["Mean_Unemployment_Rate"].idxmin()]
    top_state = state_df.iloc[0]
    lowest_state = state_df.iloc[-1]
    top_region = regional_df.iloc[0]
    lowest_region = regional_df.iloc[-1]

    summary_metrics: dict[str, Any] = {
        "data_quality": quality_report,
        "overall_mean_unemployment_rate": round(float(df["Unemployment_Rate"].mean()), 2),
        "overall_median_unemployment_rate": round(float(df["Unemployment_Rate"].median()), 2),
        "overall_max_unemployment_rate": round(float(df["Unemployment_Rate"].max()), 2),
        "peak_month": {
            "month": str(peak_row["Month_Name"]),
            "mean_rate": float(peak_row["Mean_Unemployment_Rate"]),
        },
        "lowest_month": {
            "month": str(lowest_row["Month_Name"]),
            "mean_rate": float(lowest_row["Mean_Unemployment_Rate"]),
        },
        "highest_region": {
            "region": str(top_region["Region"]),
            "mean_rate": float(top_region["Mean_Unemployment_Rate"]),
        },
        "lowest_region": {
            "region": str(lowest_region["Region"]),
            "mean_rate": float(lowest_region["Mean_Unemployment_Rate"]),
        },
        "highest_state": {
            "state": str(top_state["State"]),
            "mean_rate": float(top_state["Mean_Unemployment_Rate"]),
            "max_rate": float(top_state["Max_Unemployment_Rate"]),
        },
        "lowest_state": {
            "state": str(lowest_state["State"]),
            "mean_rate": float(lowest_state["Mean_Unemployment_Rate"]),
        },
        "covid_phase_summary": phase_summary,
    }

    with (out_dir / "summary_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=2)

    charts = [
        str(plot_monthly_trend(monthly_df, out_dir / "01_monthly_unemployment_trend.png")),
        str(plot_regional_comparison(regional_df, out_dir / "02_regional_unemployment_comparison.png")),
        str(plot_state_average_unemployment(state_df, out_dir / "03_state_average_unemployment.png")),
        str(plot_covid_lockdown_impact_by_region(df, out_dir / "04_covid_lockdown_impact_by_region.png")),
        str(plot_state_month_heatmap(df, out_dir / "05_state_month_heatmap.png")),
        str(plot_unemployment_vs_labour_participation(df, out_dir / "06_unemployment_vs_labour_participation.png")),
    ]
    summary_metrics["charts"] = charts
    return summary_metrics


if __name__ == "__main__":
    summary = run_analysis()
    print("Unemployment Analysis Complete")
    print("=" * 45)
    print(f"Overall Mean Unemployment Rate: {summary['overall_mean_unemployment_rate']}%")
    print(f"Peak Month:   {summary['peak_month']['month']} ({summary['peak_month']['mean_rate']}%)")
    print(f"Lowest Month: {summary['lowest_month']['month']} ({summary['lowest_month']['mean_rate']}%)")
    print(f"Highest Region: {summary['highest_region']['region']} ({summary['highest_region']['mean_rate']}%)")
    print(f"Lowest Region:  {summary['lowest_region']['region']} ({summary['lowest_region']['mean_rate']}%)")
    print(f"Highest State:  {summary['highest_state']['state']} (avg {summary['highest_state']['mean_rate']}%)")
    print(f"Lowest State:   {summary['lowest_state']['state']} (avg {summary['lowest_state']['mean_rate']}%)")
    print(f"Generated {len(summary['charts'])} charts in {RESULTS_DIR}")
