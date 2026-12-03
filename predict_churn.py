import argparse
from pathlib import Path
import joblib
import pandas as pd

from src.ml_models import FEATURE_COLS


def predict_customer_churn(
    recency_days: float,
    frequency: int,
    monetary_value: float,
    avg_order_value: float,
    tenure_months: int,
    support_tickets: int,
    avg_session_minutes: float,
    return_rate: float,
    avg_discount_pct: float,
) -> float:
    model_path = Path(__file__).resolve().parent / "outputs" / "models" / "best_churn_model.joblib"
    model = joblib.load(model_path)
    row = pd.DataFrame(
        [
            {
                "recency_days": recency_days,
                "frequency": frequency,
                "monetary_value": monetary_value,
                "avg_order_value": avg_order_value,
                "tenure_months": tenure_months,
                "support_tickets": support_tickets,
                "avg_session_minutes": avg_session_minutes,
                "return_rate": return_rate,
                "avg_discount_pct": avg_discount_pct,
            }
        ]
    )[FEATURE_COLS]
    return float(model.predict_proba(row)[0, 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score customer churn probability from saved ML model.")
    parser.add_argument("--recency-days", type=float, default=95)
    parser.add_argument("--frequency", type=int, default=4)
    parser.add_argument("--monetary-value", type=float, default=620.0)
    parser.add_argument("--avg-order-value", type=float, default=155.0)
    parser.add_argument("--tenure-months", type=int, default=10)
    parser.add_argument("--support-tickets", type=int, default=3)
    parser.add_argument("--avg-session-minutes", type=float, default=8.5)
    parser.add_argument("--return-rate", type=float, default=0.20)
    parser.add_argument("--avg-discount-pct", type=float, default=12.0)
    args = parser.parse_args()

    prob = predict_customer_churn(
        args.recency_days,
        args.frequency,
        args.monetary_value,
        args.avg_order_value,
        args.tenure_months,
        args.support_tickets,
        args.avg_session_minutes,
        args.return_rate,
        args.avg_discount_pct,
    )
    print(f"Predicted churn probability: {prob * 100:.2f}%")
