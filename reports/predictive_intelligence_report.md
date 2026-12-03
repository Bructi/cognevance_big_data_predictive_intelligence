# Predictive Intelligence & Business Recommendations Report

**Organization:** Cognevance Technologies  
**Domain:** Data Science & Data Analytics (Level 3 — Advanced)  
**Prepared By:** Aniket Dhoke  
**Repository:** `cognevance_big_data_predictive_intelligence`  

---

## 1. Executive Summary

This project implements an end-to-end big data analytics and predictive intelligence pipeline across **101,000 raw e-commerce transactions** (**100,000 clean transactions**, **9,921 unique customers**, **\$19,019,027.23** total GMV). Using **DuckDB SQL** on **Apache Parquet** columnar storage, transaction-level events were aggregated into a customer RFM + behavioral feature store. Three supervised classifiers were trained and evaluated for churn prediction, with **Random Forest** achieving **0.9547 ROC-AUC**, identifying **314 High-Risk customers** representing **\$132,850.19** in immediate revenue exposure alongside **457 Medium-Risk customers** (**\$317,765.47**).

---

## 2. Big Data Warehouse & Preprocessing Summary

- **Raw Ingestion:** `data/raw/ecommerce_transactions_raw.parquet` (101,000 rows)
- **Cleaning & Validation:** Removed **1,000** duplicate transactions, corrected **120** negative net amounts, and imputed **1,500** missing discount values using category medians.
- **Analytical Warehouse:** `data/warehouse/transactions_clean.parquet` (100,000 rows) and `data/warehouse/customer_features.parquet` (9,921 customer profiles).
- **Power BI / Tableau Exports:** Pre-aggregated star-schema CSVs exported to `outputs/bi_exports/`.

---

## 3. Predictive Model Leaderboard (5-Fold Stratified CV + Holdout)

| Model | Holdout ROC-AUC | 5-Fold CV AUC | F1 Score | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | **0.9550** | 0.9569 ± 0.0026 | 0.5135 | 0.6552 | 0.4222 |
| **Random Forest** | 0.9507 | 0.9577 ± 0.0047 | 0.4372 | 0.5875 | 0.3481 |
| **Logistic Regression** | 0.9353 | 0.9404 ± 0.0077 | 0.4495 | 0.5904 | 0.3630 |

### Customer Lifetime Value (CLV) Regression
- **Model:** `HistGradientBoostingRegressor`
- **Holdout $R^2$:** **0.9763** (`MAE = $43.05`)
- **Total Expected Annual Revenue-at-Risk** ($\sum p_{\text{churn}} \times \widehat{\text{CLV}}$): **\$491,503.09** (**\$247,177.64** in High-Risk accounts)

### Top Behavioral Drivers of Churn (Random Forest Feature Importance)
1. `recency_days` (**0.2247**) — #1 signal; inactivity precedes churn sharply.
2. `frequency` (**0.1657**) — Repeat purchase cadence strongly protects retention.
3. `monetary_value` (**0.1385**) — Higher lifetime spend correlates with stickiness.
4. `avg_session_minutes` (**0.1265**) — Deeper browsing engagement signals intent.
5. `avg_order_value` (**0.0780**), `support_tickets` (**0.0689**), `tenure_months` (**0.0688**).

---

## 4. Customer Segmentation & Revenue Exposure

### 4.1 K-Means Personas ($k = 4$)
| Segment | Customers | Avg Monetary (\$) | Avg Frequency | Avg Recency (Days) | Churn Rate (%) | Total Revenue (\$) |
|---|---:|---:|---:|---:|---:|---:|
| **Champions** | 1,914 | 3,873.24 | 19.26 | 36.84 | 0.16% | 7,413,380.72 |
| **Loyal Growth** | 3,343 | 1,598.14 | 8.66 | 71.12 | 5.32% | 5,342,592.30 |
| **At-Risk High-Value** | 3,355 | 1,591.50 | 8.70 | 71.37 | 1.79% | 5,339,490.36 |
| **Dormant / Price-Sensitive** | 1,309 | 705.55 | 3.84 | 324.89 | 33.31% | 923,563.85 |

### 4.2 Churn Risk Tiers
| Risk Tier | Customers | Avg Churn Prob | Revenue Exposure (\$) |
|---|---:|---:|---:|
| **High Risk** | 314 | 0.77 | 132,850.19 |
| **Medium Risk** | 457 | 0.45 | 317,765.47 |
| **Low Risk** | 9,150 | 0.02 | 18,568,411.57 |

---

## 5. Business Recommendations

1. **Automated 60-Day Recency Trigger:** Since `recency_days` is the strongest churn predictor (`0.2247` importance) and **Dormant / Price-Sensitive** customers average **324.89 days** since last order with a **33.31%** churn rate, trigger automated win-back campaigns at **45–60 days** of inactivity.
2. **Protect High-Risk & Medium-Risk Revenue (\$450.6K Combined):** Prioritize concierge outreach for the **314 High-Risk customers** (**\$132,850.19** exposure) and targeted bundle offers for the **457 Medium-Risk customers** (**\$317,765.47** exposure).
3. **VIP Retention for Champions:** **Champions** (1,914 customers, 19.3% of the base) generate **\$7.41M** (**39.0%** of total GMV) with just **0.16%** churn—protecting them with early-access perks yields the highest retention ROI.

---

## 6. Reflection, Key Learnings & Gratitude

Designing this Level 3 architecture showed how cleanly **DuckDB + Parquet** handles 100k+ transactions in-process without heavy cluster overhead, and how pairing **SQL feature engineering**, **multi-model ML benchmarking**, and **interactive BI dashboards** turns raw events into immediate retention decisions.

Thank you to **Cognevance Technologies** for creating a comprehensive, three-level Data Science & Data Analytics track.

*Prepared by **Aniket Dhoke**.*
