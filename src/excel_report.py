from pathlib import Path
from typing import Any
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows


HEADER_FILL = PatternFill(start_color="0D253D", end_color="0D253D", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
TITLE_FONT = Font(color="0D253D", bold=True, size=14)


def _write_sheet(wb: Workbook, title: str, df: pd.DataFrame) -> Any:
    ws = wb.create_sheet(title=title)
    for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), start=1):
        ws.append(row)
        if r_idx == 1:
            for cell in ws[r_idx]:
                cell.fill = HEADER_FILL
                cell.font = HEADER_FONT
                cell.alignment = Alignment(horizontal="center", vertical="center")
    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        ws.column_dimensions[col[0].column_letter].width = max(max_len + 4, 12)
    return ws


def build_big_data_excel_dashboard(
    warehouse_data: dict[str, Any],
    ml_results: dict[str, Any],
    output_path: Path,
) -> Path:
    wb = Workbook()
    ws_kpi = wb.active
    assert ws_kpi is not None
    ws_kpi.title = "Executive_KPIs"
    ws_kpi["A1"] = "Big Data Analytics & Predictive Intelligence — Aniket Dhoke"
    ws_kpi["A1"].font = TITLE_FONT

    rep = warehouse_data["report"]
    total_gmv = float(warehouse_data["monthly_kpis"]["total_gmv"].sum())
    rows = [
        ("Metric", "Value"),
        ("Clean Transactions Processed", rep.clean_rows),
        ("Unique Customers Modeled", rep.unique_customers),
        ("Total E-Commerce GMV ($)", round(total_gmv, 2)),
        ("Overall Churn Rate (%)", ml_results["overall_churn_rate_pct"]),
        ("Best Predictive Model", ml_results["best_model_name"]),
        ("Best Model ROC-AUC", ml_results["best_roc_auc"]),
        ("High-Risk Revenue Exposure ($)", ml_results["high_risk_revenue"]),
    ]
    for idx, (k, v) in enumerate(rows, start=3):
        ws_kpi[f"A{idx}"] = k
        ws_kpi[f"B{idx}"] = v
        if idx == 3:
            ws_kpi[f"A{idx}"].fill = HEADER_FILL
            ws_kpi[f"B{idx}"].fill = HEADER_FILL
            ws_kpi[f"A{idx}"].font = HEADER_FONT
            ws_kpi[f"B{idx}"].font = HEADER_FONT
    ws_kpi.column_dimensions["A"].width = 36
    ws_kpi.column_dimensions["B"].width = 22

    _write_sheet(wb, "Model_Leaderboard", ml_results["leaderboard"])
    ws_seg = _write_sheet(wb, "Customer_Segments", ml_results["segment_summary"])

    chart = BarChart()
    chart.title = "Revenue by Customer Segment"
    chart.y_axis.title = "Total Revenue ($)"
    chart.x_axis.title = "Segment"
    data_ref = Reference(ws_seg, min_col=7, min_row=1, max_row=len(ml_results["segment_summary"]) + 1)
    cats_ref = Reference(ws_seg, min_col=1, min_row=2, max_row=len(ml_results["segment_summary"]) + 1)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    chart.legend = None
    ws_seg.add_chart(chart, "I2")

    _write_sheet(wb, "Churn_Risk_Tiers", ml_results["risk_summary"])
    _write_sheet(wb, "Category_Summary", warehouse_data["category_summary"])
    _write_sheet(wb, "Region_Summary", warehouse_data["region_summary"])
    _write_sheet(wb, "Monthly_KPIs", warehouse_data["monthly_kpis"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)
    return output_path
