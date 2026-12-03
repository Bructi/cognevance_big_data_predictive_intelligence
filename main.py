import json
from pathlib import Path

from src.excel_report import build_big_data_excel_dashboard
from src.generate_big_data import generate_big_ecommerce_dataset
from src.html_report import build_predictive_html_dashboard
from src.ml_models import train_predictive_models
from src.visualizations import generate_big_data_charts
from src.warehouse_pipeline import run_duckdb_warehouse


def main() -> None:
    root = Path(__file__).resolve().parent
    raw_parquet = root / "data" / "raw" / "ecommerce_transactions_raw.parquet"
    warehouse_dir = root / "data" / "warehouse"
    bi_exports_dir = root / "outputs" / "bi_exports"
    models_dir = root / "outputs" / "models"
    charts_dir = root / "outputs" / "charts"
    summary_dir = root / "outputs" / "summaries"

    if not raw_parquet.exists():
        generate_big_ecommerce_dataset(raw_parquet)

    warehouse_data = run_duckdb_warehouse(raw_parquet, warehouse_dir, bi_exports_dir)
    ml_results = train_predictive_models(
        warehouse_data["customer_features"],
        models_dir=models_dir,
    )
    ml_results["scored_customers"].to_csv(bi_exports_dir / "scored_customers.csv", index=False)

    chart_paths = generate_big_data_charts(warehouse_data, ml_results, charts_dir)
    excel_path = build_big_data_excel_dashboard(
        warehouse_data,
        ml_results,
        root / "outputs" / "Big_Data_Executive_Dashboard.xlsx",
    )
    html_path = build_predictive_html_dashboard(
        warehouse_data,
        ml_results,
        chart_paths,
        root / "reports" / "predictive_intelligence_dashboard.html",
    )

    summary_dir.mkdir(parents=True, exist_ok=True)
    ml_results["leaderboard"].to_csv(summary_dir / "model_leaderboard.csv", index=False)
    ml_results["segment_summary"].to_csv(summary_dir / "segment_summary.csv", index=False)
    ml_results["risk_summary"].to_csv(summary_dir / "risk_summary.csv", index=False)
    ml_results["feature_importance"].to_csv(summary_dir / "feature_importance.csv", index=False)
    ml_results["watchlist"].to_csv(summary_dir / "top_25_watchlist.csv", index=False)

    metrics_payload = {
        "warehouse": warehouse_data["report"].__dict__,
        "total_gmv": round(float(warehouse_data["monthly_kpis"]["total_gmv"].sum()), 2),
        "best_model": ml_results["best_model_name"],
        "best_roc_auc": ml_results["best_roc_auc"],
        "clv_metrics": ml_results["clv_metrics"],
        "overall_churn_rate_pct": ml_results["overall_churn_rate_pct"],
        "high_risk_revenue": ml_results["high_risk_revenue"],
        "total_expected_annual_risk": ml_results["total_expected_annual_risk"],
        "charts_generated": [p.name for p in chart_paths],
    }
    (summary_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("Level 3 Big Data & Predictive Intelligence pipeline completed.")
    print(f"Clean transactions: {warehouse_data['report'].clean_rows:,} | Customers: {warehouse_data['report'].unique_customers:,}")
    print(f"Best model: {ml_results['best_model_name']} (ROC-AUC: {ml_results['best_roc_auc']})")
    print(f"High-risk revenue exposure: ${ml_results['high_risk_revenue']:,.2f}")
    print(f"Charts generated: {len(chart_paths)}")
    print(f"Excel dashboard: {excel_path}")
    print(f"HTML dashboard: {html_path}")


if __name__ == "__main__":
    main()
