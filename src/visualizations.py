from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")
PALETTE = ["#0d253d", "#533afd", "#2e75b6", "#4bacc6", "#ea2261", "#f79646"]


def _save_fig(fig: Figure, output_dir: Path, filename: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_big_data_charts(
    warehouse_data: dict[str, Any],
    ml_results: dict[str, Any],
    output_dir: Path,
) -> list[Path]:
    saved: list[Path] = []
    monthly = warehouse_data["monthly_kpis"]

    fig, ax1 = plt.subplots(figsize=(12, 5.2))
    ax1.plot(monthly["year_month"], monthly["total_gmv"], marker="o", color="#533afd", linewidth=2.2, label="Monthly GMV ($)")
    ax1.set_title("Monthly Gross Merchandise Value (GMV) & Order Volume", fontsize=14, fontweight="bold", pad=12)
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Total GMV ($)", color="#533afd")
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.bar(monthly["year_month"], monthly["total_orders"], alpha=0.22, color="#0d253d", label="Total Orders")
    ax2.set_ylabel("Order Count", color="#0d253d")
    saved.append(_save_fig(fig, output_dir, "01_monthly_gmv_and_orders.png"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cat = warehouse_data["category_summary"]
    b1 = axes[0].bar(cat["category"], cat["total_gmv"].to_numpy(dtype=float), color=PALETTE[: len(cat)])
    axes[0].set_title("Total GMV by Product Category", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("GMV ($)")
    axes[0].tick_params(axis="x", rotation=15)
    for bar in b1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h * 1.01, f"${h/1e6:.2f}M", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, float(cat["total_gmv"].max()) * 1.15)

    reg = warehouse_data["region_summary"]
    b2 = axes[1].bar(reg["region"], reg["total_gmv"].to_numpy(dtype=float), color=["#0d253d", "#533afd", "#2e75b6", "#4bacc6", "#8064a2"][: len(reg)])
    axes[1].set_title("Total GMV by Region", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("GMV ($)")
    axes[1].tick_params(axis="x", rotation=15)
    for bar in b2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h * 1.01, f"${h/1e6:.2f}M", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_ylim(0, float(reg["total_gmv"].max()) * 1.15)
    fig.suptitle("E-Commerce Revenue Distribution Across Categories & Regions", fontsize=15, fontweight="bold", y=1.02)
    saved.append(_save_fig(fig, output_dir, "02_category_and_region_gmv.png"))

    pay = warehouse_data["payment_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    axes[0].pie(pay["total_gmv"], labels=pay["payment_method"], autopct="%1.1f%%", startangle=140, colors=PALETTE[: len(pay)])
    axes[0].set_title("GMV Share by Payment Method", fontsize=13, fontweight="bold")
    axes[1].bar(pay["payment_method"], pay["return_rate_pct"].to_numpy(dtype=float), color="#ea2261")
    axes[1].set_title("Return Rate (%) by Payment Method", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Return Rate (%)")
    axes[1].tick_params(axis="x", rotation=12)
    saved.append(_save_fig(fig, output_dir, "03_payment_method_and_returns.png"))

    fig, ax = plt.subplots(figsize=(8.5, 6))
    roc_curves = ml_results["roc_curves"]
    lb = ml_results["leaderboard"].set_index("model")
    line_colors = {"HistGradientBoosting": "#533afd", "Random Forest": "#0d253d", "Logistic Regression": "#4bacc6"}
    for model_name, curve in roc_curves.items():
        auc_val = lb.loc[model_name, "roc_auc"]
        ax.plot(curve["fpr"], curve["tpr"], linewidth=2.3, color=line_colors.get(model_name, "#2e75b6"), label=f"{model_name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", label="Random Baseline")
    ax.set_title("Churn Prediction ROC Curves (Model Comparison)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    saved.append(_save_fig(fig, output_dir, "04_roc_curve_model_comparison.png"))

    imp = ml_results["feature_importance"].sort_values(by="importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(imp["feature"], imp["importance"].to_numpy(dtype=float), color="#533afd")
    ax.set_title("Top Behavioral Drivers of Customer Churn (Feature Importance)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Relative Importance")
    saved.append(_save_fig(fig, output_dir, "05_feature_importance_churn_drivers.png"))

    scored = ml_results["scored_customers"]
    sample_df = scored.sample(n=min(2500, len(scored)), random_state=42)
    fig, ax = plt.subplots(figsize=(9.5, 6))
    sns.scatterplot(
        data=sample_df,
        x="recency_days",
        y="monetary_value",
        hue="segment",
        palette="viridis",
        alpha=0.65,
        s=38,
        ax=ax,
    )
    ax.set_title("Customer Segmentation (K-Means RFM Personas)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Recency (Days Since Last Order)")
    ax.set_ylabel("Customer Lifetime Spend ($)")
    saved.append(_save_fig(fig, output_dir, "06_customer_segments_rfm.png"))

    risk = ml_results["risk_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    risk_colors = {"High Risk": "#ea2261", "Medium Risk": "#f79646", "Low Risk": "#2e75b6"}
    bar_colors = [risk_colors.get(t, "#0d253d") for t in risk["risk_tier"]]
    axes[0].bar(risk["risk_tier"], risk["customers"].to_numpy(dtype=float), color=bar_colors)
    axes[0].set_title("Customer Count by Churn Risk Tier", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Customers")
    axes[1].bar(risk["risk_tier"], risk["revenue_at_risk"].to_numpy(dtype=float), color=bar_colors)
    axes[1].set_title("Revenue Exposure ($) by Risk Tier", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Total Customer Spend ($)")
    fig.suptitle("Predictive Churn Risk & Revenue Exposure", fontsize=15, fontweight="bold", y=1.02)
    saved.append(_save_fig(fig, output_dir, "07_churn_risk_revenue_exposure.png"))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    scored_copy = scored.copy()
    scored_copy["tenure_bin"] = pd.cut(scored_copy["tenure_months"], bins=[0, 12, 24, 36, 60], labels=["0-12m", "13-24m", "25-36m", "37m+"])
    scored_copy["recency_bin"] = pd.cut(scored_copy["recency_days"], bins=[-1, 30, 90, 180, 1000], labels=["<=30d", "31-90d", "91-180d", "180d+"])
    pivot = scored_copy.pivot_table(index="tenure_bin", columns="recency_bin", values="churn_probability", aggfunc="mean", observed=False) * 100
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[0])
    axes[0].set_title("Churn Probability (%) Matrix: Tenure vs. Recency", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Recency Band")
    axes[0].set_ylabel("Customer Tenure")

    sample_clv = scored.sample(n=min(2000, len(scored)), random_state=42)
    sns.scatterplot(
        data=sample_clv,
        x="churn_probability",
        y="predicted_annual_clv",
        hue="risk_tier",
        palette={"High Risk": "#ea2261", "Medium Risk": "#f79646", "Low Risk": "#2e75b6"},
        alpha=0.65,
        s=36,
        ax=axes[1],
    )
    axes[1].axvline(0.65, color="#ea2261", linestyle="--", linewidth=1.4)
    axes[1].set_title("Action Matrix: Predicted Annual CLV vs. Churn Risk", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Predicted Churn Probability")
    axes[1].set_ylabel("Predicted Annual CLV ($)")
    fig.suptitle("Retention Prioritization: Cohort Matrix & CLV Exposure", fontsize=15, fontweight="bold", y=1.02)
    saved.append(_save_fig(fig, output_dir, "08_cohort_retention_and_clv_matrix.png"))

    return saved
