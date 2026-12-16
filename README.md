# Unemployment Analysis with Python — CodeAlpha Data Science Internship

A beginner-friendly, well-structured Data Science project analyzing monthly unemployment trends across Indian states and regions during 2020 (including the COVID-19 lockdown shock and recovery) using **Python**, **Pandas**, **NumPy**, **Matplotlib**, and **Seaborn**.

---

## Project Overview

Unemployment rate is one of the most important indicators of economic health. When COVID-19 lockdowns began in early 2020, millions of jobs were affected almost overnight. In this project, we clean real monthly unemployment data, explore how unemployment changed month by month, compare regions and states, and explain every visualization in simple English.

---

## Dataset Description

- **Raw File:** [`dataset/Unemployment_Rate_upto_11_2020.csv`](dataset/Unemployment_Rate_upto_11_2020.csv) (public Kaggle / CMIE India Unemployment dataset)
- **Cleaned File:** [`dataset/cleaned_unemployment.csv`](dataset/cleaned_unemployment.csv)
- **Size:** `267` monthly observations across `27` States/UTs and `5` macro-regions (`North`, `South`, `East`, `West`, `Northeast`)
- **Date Range:** `January 2020` to `October 2020` (`10` months)
- **Missing Values:** `0`

### Data Cleaning Performed (`src/data_cleaning.py`)
1. Stripped extra leading/trailing spaces from column names and text columns.
2. Renamed columns cleanly (`Region` → `State`, `Region.1` → `Region`, etc.).
3. Corrected swapped `longitude` / `latitude` labels from the source CSV into accurate `Latitude` and `Longitude` columns.
4. Converted `Date` strings to `datetime` and created `Month_Name` and `COVID_Phase` (`Pre-Lockdown (Jan-Mar)`, `Lockdown Shock (Apr-May)`, `Post-Lockdown Recovery (Jun-Oct)`).
5. Computed `Estimated_Labour_Force` using NumPy.

---

## Tools & Libraries Used

- **Python 3.11**
- **Pandas** — loading, cleaning, grouping, and summarizing tabular data
- **NumPy** — numerical computations and array operations
- **Matplotlib & Seaborn** — creating clear line plots, bar charts, heatmaps, and scatter plots
- **Jupyter Notebook** — interactive step-by-step analysis
- **Pytest** — automated verification tests

---

## Project Folder Structure

```text
CodeAlpha_UnemploymentAnalysis/
├── dataset/
│   ├── Unemployment_Rate_upto_11_2020.csv   # Raw dataset
│   └── cleaned_unemployment.csv             # Cleaned & enriched dataset
├── notebooks/
│   └── Unemployment_Analysis.ipynb          # Executed step-by-step notebook
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py                     # Data loading & preprocessing
│   └── analysis.py                          # Trend/regional analysis & 6 charts
├── results/
│   ├── summary_metrics.json                 # Key metrics in JSON format
│   ├── monthly_trend.csv                    # Monthly national averages
│   ├── regional_comparison.csv              # Regional averages & peaks
│   ├── state_summary.csv                    # State-by-state summary
│   └── 01_*.png .. 06_*.png                 # 6 visualizations
├── tests/
│   ├── __init__.py
│   └── test_unemployment_analysis.py        # Automated tests
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Key Findings

- **Overall Average Unemployment Rate (Jan–Oct 2020):** **12.24%** (Median: **9.65%**)
- **COVID-19 Lockdown Spike:** Mean unemployment jumped from **9.20%** in January 2020 to a peak of **23.24%** in **May 2020**, before recovering to **8.03%** in **October 2020**.
- **Regional Comparison:**

| Region | States | Mean Unemployment Rate (%) | Max Unemployment Rate (%) | Mean Labour Participation (%) |
| :--- | :---: | :---: | :---: | :---: |
| **North** | 8 | 15.89% | 43.22% | 38.70% |
| **East** | 4 | 13.92% | 59.23% | 40.11% |
| **Northeast** | 4 | 10.95% | 41.23% | 52.06% |
| **South** | 6 | 10.45% | 75.85% | 40.44% |
| **West** | 5 | 8.24% | 21.98% | 41.26% |

- **State Highlights:** **Haryana** (`27.48%` avg) and **Tripura** (`25.06%` avg) had the highest average unemployment across 2020, while **Puducherry** saw the single highest monthly spike (`75.85%` in April 2020). **Meghalaya** (`3.87%` avg) had the lowest average unemployment.

---

## Visualizations & Simple Explanations

### 1. Monthly Unemployment Rate Trend
![Monthly Unemployment Rate Trend](results/01_monthly_unemployment_trend.png)  
**Simple Explanation:** This line chart tracks India's average and median unemployment rate each month in 2020. From January to March, unemployment stayed around 9%–11%. When the nationwide lockdown began in April and May, unemployment more than doubled, peaking at **23.24%** in May 2020, then dropped back toward pre-lockdown levels from June to October as businesses reopened.

---

### 2. Regional Unemployment Comparison
![Regional Unemployment Comparison](results/02_regional_unemployment_comparison.png)  
**Simple Explanation:** This bar chart compares the overall 2020 average unemployment rate across five Indian regions. **North India** (`15.89%`) and **East India** (`13.92%`) experienced the highest average unemployment, while **West India** (`8.24%`) had the lowest average.

---

### 3. State-by-State Average Unemployment
![State Average Unemployment](results/03_state_average_unemployment.png)  
**Simple Explanation:** This horizontal bar chart ranks all 27 states/UTs from lowest to highest average unemployment rate. States at the top like **Haryana** (`27.48%`) and **Tripura** (`25.06%`) faced persistent high unemployment, while states near the bottom like **Meghalaya** (`3.87%`) and **Assam** (`4.86%`) remained much more stable.

---

### 4. COVID-19 Lockdown Impact by Region
![COVID Lockdown Impact by Region](results/04_covid_lockdown_impact_by_region.png)  
**Simple Explanation:** This grouped bar chart splits 2020 into **Pre-Lockdown (Jan–Mar)**, **Lockdown Shock (Apr–May)**, and **Post-Lockdown Recovery (Jun–Oct)**. It shows that **East** and **South** India experienced huge sudden jumps during April–May, while **North** India stayed relatively high even after reopening.

---

### 5. Monthly Unemployment Heatmap by State
![State Month Heatmap](results/05_state_month_heatmap.png)  
**Simple Explanation:** This color-coded grid shows every state's exact unemployment percentage month by month. Darker red cells highlight severe job losses—especially in April and May 2020 (such as Puducherry at `75.8%` and Jharkhand at `59.2%`). Light yellow cells indicate low unemployment.

---

### 6. Unemployment Rate vs. Labour Participation Rate
![Unemployment vs Labour Participation](results/06_unemployment_vs_labour_participation.png)  
**Simple Explanation:** Each dot represents one state in one month. During the April–May lockdown (`x` markers), points shift upward (higher unemployment) and left (lower labour participation), meaning fewer people were able to participate in the workforce during strict lockdowns. **Northeast** states stand out on the right with consistently high labour participation (`52.06%` average).

---

## How to Run This Project

### 1. Install Dependencies
```bash
cd CodeAlpha_UnemploymentAnalysis
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Data Cleaning & Full Analysis
```bash
python -m src.data_cleaning
python -m src.analysis
```

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Open or Execute the Jupyter Notebook
```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/Unemployment_Analysis.ipynb
```
