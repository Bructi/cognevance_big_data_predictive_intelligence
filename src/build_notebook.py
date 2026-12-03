from pathlib import Path
import nbformat as nbf


def build_notebook(notebook_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# Level 3: Big Data Analytics & Predictive Intelligence\n"
            "**Cognevance Technologies — Data Science & Data Analytics**  \n"
            "**Author:** Aniket Dhoke\n\n"
            "End-to-end big data analytics pipeline using **Parquet + DuckDB SQL**, **Scikit-Learn**, **K-Means Segmentation**, and **Executive BI Dashboards**."
        ),
        nbf.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if str(PROJECT_ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "from src.warehouse_pipeline import run_duckdb_warehouse\n"
            "from src.ml_models import train_predictive_models\n"
            "from src.visualizations import generate_big_data_charts"
        ),
        nbf.v4.new_markdown_cell("## 1. DuckDB OLAP Warehouse & RFM Feature Engineering"),
        nbf.v4.new_code_cell(
            "warehouse_data = run_duckdb_warehouse(\n"
            "    PROJECT_ROOT / 'data' / 'raw' / 'ecommerce_transactions_raw.parquet',\n"
            "    PROJECT_ROOT / 'data' / 'warehouse',\n"
            "    PROJECT_ROOT / 'outputs' / 'bi_exports',\n"
            ")\n"
            "print(warehouse_data['report'])\n"
            "display(warehouse_data['category_summary'])"
        ),
        nbf.v4.new_markdown_cell("## 2. Churn Prediction Models & Customer Segmentation"),
        nbf.v4.new_code_cell(
            "ml_results = train_predictive_models(warehouse_data['customer_features'], models_dir=PROJECT_ROOT / 'outputs' / 'models')\n"
            "display(ml_results['leaderboard'])\n"
            "display(ml_results['segment_summary'])"
        ),
        nbf.v4.new_markdown_cell("## 3. Generate Predictive & BI Visualizations"),
        nbf.v4.new_code_cell(
            "charts = generate_big_data_charts(warehouse_data, ml_results, PROJECT_ROOT / 'outputs' / 'charts')\n"
            "print(f'Generated {len(charts)} charts.')"
        ),
    ]
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    with notebook_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = root / "notebooks" / "big_data_predictive_intelligence.ipynb"
    build_notebook(out)
    print(f"Created notebook: {out}")
