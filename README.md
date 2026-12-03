# Cognevance Technologies — Level 3: Big Data Analytics & Predictive Intelligence

**Project Title:** Big Data Analytics & Predictive Intelligence  
**Level:** Level 3 (Advanced)  
**Domain:** Data Science & Data Analytics  
**Author:** Aniket Dhoke  

An end-to-end big data analytics and predictive intelligence platform built with **DuckDB SQL**, **Apache Parquet**, **Scikit-Learn**, **K-Means Segmentation**, and an interactive **Executive BI Dashboard**.

---

## Architecture

```mermaid
flowchart LR
    A["Raw Parquet (101k Transactions)"] --> B["DuckDB & Cleaning Pipeline"]
    B --> C["Clean Parquet Warehouse (100k rows)"]
    C --> D["DuckDB OLAP SQL Feature Store (9,921 Customers)"]
    D --> E["ML Churn Models (RF / HGB / LogReg)"]
    D --> F["K-Means Personas (4 Segments)"]
    E --> G["Saved .joblib Models & predict_churn.py"]
    E --> H["Interactive HTML BI Dashboard + Excel + 7 Charts"]
    F --> H
```

---

## Project Structure

```text
cognevance_big_data_predictive_intelligence/
├── data/
│   ├── raw/ecommerce_transactions_raw.parquet       # 101,000 raw e-commerce rows
│   └── warehouse/
│       ├── transactions_clean.parquet               # 100,000 cleaned transactions
│       └── customer_features.parquet                # 9,921 customer RFM & behavioral profiles
├── sql/
│   └── analytics_queries.sql                        # DuckDB OLAP & RFM SQL queries
├── notebooks/
│   └── big_data_predictive_intelligence.ipynb       # Interactive Jupyter notebook
├── outputs/
│   ├── bi_exports/                                  # Power BI / Tableau-ready CSV tables
│   ├── charts/                                      # 7 predictive & BI PNG charts
│   ├── models/                                      # Saved .joblib ML & K-Means models
│   ├── summaries/                                   # Model leaderboard, segments, metrics JSON
│   └── Big_Data_Executive_Dashboard.xlsx            # Multi-sheet Executive Excel dashboard
├── reports/
│   ├── predictive_intelligence_dashboard.html       # Interactive BI dashboard + Churn Simulator
│   ├── predictive_intelligence_report.md            # Predictive findings & recommendations
│   └── architecture_and_workflow.md                 # System architecture & pipeline workflow
├── src/
│   ├── generate_big_data.py                         # 100k+ row Parquet dataset generator
│   ├── warehouse_pipeline.py                        # DuckDB SQL warehouse & BI export pipeline
│   ├── ml_models.py                                 # Churn classifiers + K-Means segmentation
│   ├── visualizations.py                            # 7 executive & ML charts
│   ├── excel_report.py                              # Multi-sheet Excel dashboard builder
│   ├── html_report.py                               # Interactive HTML BI dashboard builder
│   └── build_notebook.py                            # Notebook generator
├── tests/
│   └── test_pipeline.py                             # End-to-end pytest verification
├── main.py                                          # Full pipeline runner
├── predict_churn.py                                 # CLI churn scorer using saved ML model
└── pyproject.toml                                   # Dependencies & pytest configuration
```

---

## Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Run the full Big Data & ML pipeline
uv run python main.py

# 3. Score a customer from the CLI using the saved ML model
uv run python predict_churn.py --recency-days 95 --frequency 4 --support-tickets 3

# 4. Run automated tests
uv run pytest -v
```

---

## Key Verified Outcomes

- **Warehouse Scale:** **100,000** clean transactions across **9,921** customers (**\$19,019,027.23** total GMV).
- **Churn Model Performance (5-Fold CV):** **HistGradientBoosting** led with **0.9550** holdout ROC-AUC (**0.9569 ± 0.0026** 5-fold CV AUC), ahead of Random Forest (**0.9507**) and Logistic Regression (**0.9353**).
- **Customer Lifetime Value (CLV) Regression:** `HistGradientBoostingRegressor` achieved **$R^2 = 0.9763$** (`MAE = $43.05`), quantifying **\$491,503.09** in total expected annual revenue-at-risk (**\$247,177.64** in High-Risk accounts).
- **Customer Personas:** **Champions** (1,914 customers) generate **\$7.41M** (39.0% of GMV) at **0.16%** churn, whereas **Dormant / Price-Sensitive** customers (1,309) show **33.31%** churn.

---

## Visualizations Preview

![ROC Curve Model Comparison](outputs/charts/04_roc_curve_model_comparison.png)
![Top Behavioral Drivers of Churn](outputs/charts/05_feature_importance_churn_drivers.png)
![Customer Segmentation RFM Personas](outputs/charts/06_customer_segments_rfm.png)
![Churn Risk and Revenue Exposure](outputs/charts/07_churn_risk_revenue_exposure.png)
![Cohort Retention and CLV Matrix](outputs/charts/08_cohort_retention_and_clv_matrix.png)
![Monthly GMV and Orders](outputs/charts/01_monthly_gmv_and_orders.png)
![Category and Region GMV](outputs/charts/02_category_and_region_gmv.png)
![Payment Method and Returns](outputs/charts/03_payment_method_and_returns.png)

---

## What I Learned & Gratitude

Working through Level 3 reinforced how **DuckDB + Parquet** brings warehouse-grade SQL analytics to a local Python environment, and how combining **supervised churn models**, **unsupervised RFM clustering**, and **interactive BI simulators** makes machine learning immediately actionable for business teams.

Thank you to **Cognevance Technologies** for designing this complete 3-level Data Science & Data Analytics journey!

*— Aniket Dhoke*
