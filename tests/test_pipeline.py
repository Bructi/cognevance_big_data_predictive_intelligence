from pathlib import Path

from src.excel_report import build_big_data_excel_dashboard
from src.generate_big_data import generate_big_ecommerce_dataset
from src.html_report import build_predictive_html_dashboard
from src.ml_models import train_predictive_models
from src.visualizations import generate_big_data_charts
from src.warehouse_pipeline import run_duckdb_warehouse


def test_warehouse_and_ml_pipeline(tmp_path: Path) -> None:
    raw_parquet = tmp_path / "raw.parquet"
    raw_df = generate_big_ecommerce_dataset(raw_parquet, n_customers=800, n_transactions=8_000, seed=7)
    assert len(raw_df) == 9_000

    wh = run_duckdb_warehouse(raw_parquet, tmp_path / "wh", tmp_path / "bi")
    assert wh["report"].clean_rows == 8_000
    assert wh["report"].duplicates_removed == 1_000
    assert wh["report"].negative_amounts_fixed == 120
    assert wh["report"].unique_customers <= 800
    assert (tmp_path / "wh" / "customer_features.parquet").exists()

    ml = train_predictive_models(wh["customer_features"], models_dir=tmp_path / "models", seed=7)
    assert ml["best_roc_auc"] > 0.75
    assert "cv_auc_mean" in ml["leaderboard"].columns
    assert ml["clv_metrics"]["r2"] > 0.70
    assert len(ml["leaderboard"]) == 3
    assert len(ml["segment_summary"]) == 4
    assert len(ml["watchlist"]) == 25
    assert (tmp_path / "models" / "best_churn_model.joblib").exists()
    assert (tmp_path / "models" / "clv_regressor.joblib").exists()

    charts = generate_big_data_charts(wh, ml, tmp_path / "charts")
    assert len(charts) == 8
    for p in charts:
        assert p.exists() and p.stat().st_size > 5_000

    xlsx = build_big_data_excel_dashboard(wh, ml, tmp_path / "exec.xlsx")
    assert xlsx.exists() and xlsx.stat().st_size > 5_000

    html = build_predictive_html_dashboard(wh, ml, charts, tmp_path / "dash.html")
    html_text = html.read_text(encoding="utf-8")
    assert html.exists() and "Aniket Dhoke" in html_text
    assert "ML_PARAMS" in html_text
    assert "Top 25 Watchlist" in html_text
