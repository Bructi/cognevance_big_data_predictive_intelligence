from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLS = [
    "recency_days",
    "frequency",
    "monetary_value",
    "avg_order_value",
    "tenure_months",
    "support_tickets",
    "avg_session_minutes",
    "return_rate",
    "avg_discount_pct",
]

CLV_FEATURE_COLS = [
    "frequency",
    "avg_order_value",
    "tenure_months",
    "support_tickets",
    "avg_session_minutes",
    "return_rate",
    "avg_discount_pct",
    "monthly_spend_velocity",
]


def train_predictive_models(
    customer_df: pd.DataFrame,
    models_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    df = customer_df.copy()
    X = df[FEATURE_COLS]
    y = df["churned"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    rf_clf = RandomForestClassifier(
        n_estimators=160,
        max_depth=10,
        random_state=seed,
        n_jobs=-1,
    )
    hgb_clf = HistGradientBoostingClassifier(
        max_iter=180,
        max_depth=6,
        learning_rate=0.06,
        random_state=seed,
    )

    candidates: dict[str, Any] = {
        "Logistic Regression": lr_pipe,
        "Random Forest": rf_clf,
        "HistGradientBoosting": hgb_clf,
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    leaderboard_rows: list[dict[str, Any]] = []
    roc_curves: dict[str, dict[str, list[float]]] = {}
    best_name = ""
    best_auc = -1.0
    best_model: Any = None

    for name, model in candidates.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        auc = float(roc_auc_score(y_test, probs))
        fpr, tpr, _ = roc_curve(y_test, probs)

        leaderboard_rows.append(
            {
                "model": name,
                "roc_auc": round(auc, 4),
                "cv_auc_mean": round(float(cv_scores.mean()), 4),
                "cv_auc_std": round(float(cv_scores.std()), 4),
                "f1_score": round(float(f1_score(y_test, preds)), 4),
                "precision": round(float(precision_score(y_test, preds)), 4),
                "recall": round(float(recall_score(y_test, preds)), 4),
            }
        )
        roc_curves[name] = {
            "fpr": [round(float(v), 4) for v in fpr[:: max(1, len(fpr) // 40)]],
            "tpr": [round(float(v), 4) for v in tpr[:: max(1, len(tpr) // 40)]],
        }
        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_model = model

    leaderboard_df = pd.DataFrame(leaderboard_rows).sort_values(by="roc_auc", ascending=False)

    rf_importance = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "importance": np.round(rf_clf.feature_importances_, 4),
        }
    ).sort_values(by="importance", ascending=False)

    df["churn_probability"] = np.round(best_model.predict_proba(X)[:, 1], 4)
    df["risk_tier"] = pd.cut(
        df["churn_probability"],
        bins=[-0.01, 0.30, 0.65, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    ).astype(str)

    y_clv = (df["monthly_spend_velocity"] * 12.0).to_numpy(dtype=float)
    X_clv_tr, X_clv_te, y_clv_tr, y_clv_te = train_test_split(
        df[CLV_FEATURE_COLS], y_clv, test_size=0.2, random_state=seed
    )
    clv_model = HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.06, random_state=seed)
    clv_model.fit(X_clv_tr, y_clv_tr)
    clv_preds_te = clv_model.predict(X_clv_te)
    clv_metrics = {
        "r2": round(float(r2_score(y_clv_te, clv_preds_te)), 4),
        "mae": round(float(mean_absolute_error(y_clv_te, clv_preds_te)), 2),
    }

    df["predicted_annual_clv"] = np.clip(clv_model.predict(df[CLV_FEATURE_COLS]), 0.0, None).round(2)
    df["expected_revenue_at_risk"] = (df["churn_probability"] * df["predicted_annual_clv"]).round(2)

    seg_cols = ["recency_days", "frequency", "monetary_value", "avg_session_minutes"]
    seg_scaler = StandardScaler()
    seg_scaled = seg_scaler.fit_transform(df[seg_cols])
    kmeans = KMeans(n_clusters=4, random_state=seed, n_init=10)
    df["cluster_id"] = kmeans.fit_predict(seg_scaled)

    cluster_stats = (
        df.groupby("cluster_id", as_index=False)
        .agg(
            monetary_mean=("monetary_value", "mean"),
            recency_mean=("recency_days", "mean"),
            frequency_mean=("frequency", "mean"),
        )
        .sort_values(by="monetary_mean", ascending=False)
        .reset_index(drop=True)
    )
    persona_names = [
        "Champions",
        "Loyal Growth",
        "At-Risk High-Value",
        "Dormant / Price-Sensitive",
    ]
    cluster_map: dict[int, str] = {}
    for idx, row in cluster_stats.iterrows():
        cid = int(row["cluster_id"])
        cluster_map[cid] = persona_names[idx]
    df["segment"] = df["cluster_id"].map(cluster_map)

    segment_summary = (
        df.groupby("segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_monetary=("monetary_value", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_recency_days=("recency_days", "mean"),
            churn_rate_pct=("churned", lambda s: s.mean() * 100),
            total_revenue=("monetary_value", "sum"),
        )
        .round(2)
        .sort_values(by="total_revenue", ascending=False)
    )

    risk_summary = (
        df.groupby("risk_tier", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_churn_prob=("churn_probability", "mean"),
            revenue_at_risk=("monetary_value", "sum"),
            expected_annual_loss=("expected_revenue_at_risk", "sum"),
        )
        .round(2)
        .sort_values(by="avg_churn_prob", ascending=False)
    )

    watchlist = (
        df.sort_values(by="expected_revenue_at_risk", ascending=False)
        .head(25)[
            [
                "customer_id",
                "region",
                "segment",
                "recency_days",
                "frequency",
                "monetary_value",
                "predicted_annual_clv",
                "churn_probability",
                "expected_revenue_at_risk",
                "risk_tier",
            ]
        ]
        .reset_index(drop=True)
    )

    high_risk_rev = float(df.loc[df["risk_tier"] == "High Risk", "monetary_value"].sum())
    total_expected_risk = float(df["expected_revenue_at_risk"].sum())

    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, models_dir / "best_churn_model.joblib")
        joblib.dump(lr_pipe, models_dir / "logistic_churn_model.joblib")
        joblib.dump(clv_model, models_dir / "clv_regressor.joblib")
        joblib.dump({"scaler": seg_scaler, "kmeans": kmeans, "cluster_map": cluster_map}, models_dir / "customer_segmentation.joblib")

    scaler_step: StandardScaler = lr_pipe.named_steps["scaler"]
    clf_step: LogisticRegression = lr_pipe.named_steps["clf"]
    live_predictor_params = {
        "features": FEATURE_COLS,
        "scaler_mean": [round(float(v), 6) for v in scaler_step.mean_],
        "scaler_scale": [round(float(v), 6) for v in scaler_step.scale_],
        "intercept": round(float(clf_step.intercept_[0]), 6),
        "coefficients": [round(float(v), 6) for v in clf_step.coef_[0]],
    }

    return {
        "scored_customers": df,
        "leaderboard": leaderboard_df,
        "roc_curves": roc_curves,
        "feature_importance": rf_importance,
        "segment_summary": segment_summary,
        "risk_summary": risk_summary,
        "watchlist": watchlist,
        "clv_metrics": clv_metrics,
        "best_model_name": best_name,
        "best_roc_auc": round(best_auc, 4),
        "high_risk_revenue": round(high_risk_rev, 2),
        "total_expected_annual_risk": round(total_expected_risk, 2),
        "overall_churn_rate_pct": round(float(df["churned"].mean() * 100), 2),
        "live_predictor_params": live_predictor_params,
    }
