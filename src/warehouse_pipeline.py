from dataclasses import dataclass
from pathlib import Path
from typing import Any
import duckdb
import pandas as pd


@dataclass
class WarehouseReport:
    raw_rows: int
    duplicates_removed: int
    negative_amounts_fixed: int
    missing_discounts_imputed: int
    clean_rows: int
    unique_customers: int


def run_duckdb_warehouse(
    raw_parquet: Path,
    warehouse_dir: Path,
    bi_exports_dir: Path,
) -> dict[str, Any]:
    raw_df = pd.read_parquet(raw_parquet)
    raw_rows = len(raw_df)

    clean_df = raw_df.drop_duplicates(subset=["transaction_id"]).reset_index(drop=True)
    duplicates_removed = raw_rows - len(clean_df)

    neg_mask = clean_df["net_amount"] < 0
    negative_amounts_fixed = int(neg_mask.sum())
    clean_df.loc[neg_mask, "net_amount"] = clean_df.loc[neg_mask, "net_amount"].abs()

    missing_discounts_imputed = int(clean_df["discount_pct"].isna().sum())
    cat_medians = clean_df.groupby("category")["discount_pct"].transform("median")
    clean_df["discount_pct"] = clean_df["discount_pct"].fillna(cat_medians).round(1)
    clean_df["order_date"] = pd.to_datetime(clean_df["order_date"])

    warehouse_dir.mkdir(parents=True, exist_ok=True)
    clean_parquet = warehouse_dir / "transactions_clean.parquet"
    clean_df.to_parquet(clean_parquet, index=False)

    con = duckdb.connect(database=":memory:")
    con.register("clean_transactions", clean_df)

    customer_features = con.execute(
        """
        WITH tx_agg AS (
            SELECT
                customer_id,
                ANY_VALUE(region) AS region,
                ANY_VALUE(signup_channel) AS signup_channel,
                MAX(tenure_months) AS tenure_months,
                MAX(support_tickets) AS support_tickets,
                ROUND(AVG(session_minutes), 1) AS avg_session_minutes,
                COUNT(*) AS frequency,
                ROUND(SUM(net_amount), 2) AS monetary_value,
                ROUND(AVG(net_amount), 2) AS avg_order_value,
                ROUND(AVG(discount_pct), 2) AS avg_discount_pct,
                ROUND(AVG(CASE WHEN is_returned THEN 1.0 ELSE 0.0 END), 4) AS return_rate,
                DATEDIFF('day', MAX(order_date), DATE '2026-01-01') AS recency_days,
                MAX(churned) AS churned
            FROM clean_transactions
            GROUP BY customer_id
        )
        SELECT
            *,
            ROUND(monetary_value / GREATEST(tenure_months, 1), 2) AS monthly_spend_velocity
        FROM tx_agg
        """
    ).fetchdf()

    monthly_kpis = con.execute(
        """
        SELECT
            STRFTIME(order_date, '%Y-%m') AS year_month,
            COUNT(*) AS total_orders,
            COUNT(DISTINCT customer_id) AS active_customers,
            ROUND(SUM(net_amount), 2) AS total_gmv,
            ROUND(AVG(net_amount), 2) AS avg_order_value,
            ROUND(AVG(CASE WHEN is_returned THEN 1.0 ELSE 0.0 END) * 100, 2) AS return_rate_pct
        FROM clean_transactions
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchdf()

    category_region_kpis = con.execute(
        """
        SELECT
            region,
            category,
            COUNT(*) AS order_count,
            ROUND(SUM(net_amount), 2) AS total_gmv,
            ROUND(AVG(net_amount), 2) AS avg_order_value,
            ROUND(AVG(CASE WHEN is_returned THEN 1.0 ELSE 0.0 END) * 100, 2) AS return_rate_pct
        FROM clean_transactions
        GROUP BY 1, 2
        ORDER BY total_gmv DESC
        """
    ).fetchdf()

    category_summary = con.execute(
        """
        SELECT
            category,
            COUNT(*) AS order_count,
            ROUND(SUM(net_amount), 2) AS total_gmv,
            ROUND(AVG(net_amount), 2) AS avg_order_value,
            ROUND(AVG(CASE WHEN is_returned THEN 1.0 ELSE 0.0 END) * 100, 2) AS return_rate_pct
        FROM clean_transactions
        GROUP BY 1
        ORDER BY total_gmv DESC
        """
    ).fetchdf()

    region_summary = con.execute(
        """
        SELECT
            region,
            COUNT(*) AS order_count,
            COUNT(DISTINCT customer_id) AS customers,
            ROUND(SUM(net_amount), 2) AS total_gmv,
            ROUND(AVG(net_amount), 2) AS avg_order_value
        FROM clean_transactions
        GROUP BY 1
        ORDER BY total_gmv DESC
        """
    ).fetchdf()

    payment_summary = con.execute(
        """
        SELECT
            payment_method,
            COUNT(*) AS order_count,
            ROUND(SUM(net_amount), 2) AS total_gmv,
            ROUND(AVG(net_amount), 2) AS avg_order_value,
            ROUND(AVG(CASE WHEN is_returned THEN 1.0 ELSE 0.0 END) * 100, 2) AS return_rate_pct
        FROM clean_transactions
        GROUP BY 1
        ORDER BY total_gmv DESC
        """
    ).fetchdf()

    con.close()

    customer_features.to_parquet(warehouse_dir / "customer_features.parquet", index=False)

    bi_exports_dir.mkdir(parents=True, exist_ok=True)
    monthly_kpis.to_csv(bi_exports_dir / "monthly_kpis.csv", index=False)
    category_region_kpis.to_csv(bi_exports_dir / "category_region_kpis.csv", index=False)
    category_summary.to_csv(bi_exports_dir / "category_summary.csv", index=False)
    region_summary.to_csv(bi_exports_dir / "region_summary.csv", index=False)
    payment_summary.to_csv(bi_exports_dir / "payment_summary.csv", index=False)
    customer_features.to_csv(bi_exports_dir / "customer_features.csv", index=False)

    report = WarehouseReport(
        raw_rows=raw_rows,
        duplicates_removed=duplicates_removed,
        negative_amounts_fixed=negative_amounts_fixed,
        missing_discounts_imputed=missing_discounts_imputed,
        clean_rows=len(clean_df),
        unique_customers=len(customer_features),
    )

    return {
        "report": report,
        "customer_features": customer_features,
        "monthly_kpis": monthly_kpis,
        "category_region_kpis": category_region_kpis,
        "category_summary": category_summary,
        "region_summary": region_summary,
        "payment_summary": payment_summary,
    }
