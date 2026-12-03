# Architecture & Workflow Documentation

**Project:** Big Data Analytics & Predictive Intelligence (Level 3)  
**Author:** Aniket Dhoke  

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    A["Raw E-Commerce Data (101k rows, Parquet)"] --> B["DuckDB & Pandas Cleaning"]
    B --> C["Clean Warehouse (transactions_clean.parquet)"]
    C --> D["DuckDB OLAP SQL (sql/analytics_queries.sql)"]
    D --> E["Customer Feature Store (customer_features.parquet)"]
    D --> F["BI Exports (outputs/bi_exports/*.csv)"]
    E --> G["ML Churn Classifiers (RF, HGB, LogReg)"]
    E --> H["K-Means Segmentation (4 Personas)"]
    G --> I["Saved Models (.joblib) & CLI (predict_churn.py)"]
    G --> J["Charts, Excel & Interactive HTML BI Dashboard"]
    H --> J
    F --> K["Power BI / Tableau Ready Tables"]
```

---

## 2. Pipeline Stages

1. **Big Data Generation (`src/generate_big_data.py`):** Produces 101,000 transaction rows across 10,000 customers, 5 regions, 5 categories, and 4 payment methods in columnar Parquet format.
2. **DuckDB OLAP Warehouse (`src/warehouse_pipeline.py`, `sql/analytics_queries.sql`):** Deduplicates transactions, fixes negative amounts, imputes missing discounts, and executes analytical SQL to build `customer_features.parquet` and Power BI/Tableau CSV exports.
3. **Predictive ML & Segmentation (`src/ml_models.py`):** Benchmarks **Random Forest**, **HistGradientBoosting**, and **Logistic Regression** (with `StandardScaler`), runs **K-Means ($k=4$)** clustering, scores all 9,921 customers into risk tiers, and saves `.joblib` models.
4. **BI & Reporting Layer (`src/visualizations.py`, `src/excel_report.py`, `src/html_report.py`):** Generates 7 charts, a multi-sheet Excel executive workbook, and an interactive HTML BI dashboard with a real-time Churn Simulator.
