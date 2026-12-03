from pathlib import Path
import numpy as np
import pandas as pd


REGIONS = ["North America", "Europe", "Asia Pacific", "Latin America", "Middle East"]
CATEGORIES = ["Electronics", "Fashion", "Home & Living", "Beauty & Health", "Sports & Outdoors"]
CHANNELS = ["Organic Search", "Paid Social", "Referral", "Email Campaign"]
PAYMENTS = ["Credit Card", "Digital Wallet", "Debit Card", "BNPL"]


def generate_big_ecommerce_dataset(
    output_parquet: Path,
    n_customers: int = 10_000,
    n_transactions: int = 100_000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    cust_ids = np.array([f"CUST{i:06d}" for i in range(1, n_customers + 1)])
    cust_regions = rng.choice(REGIONS, size=n_customers, p=[0.32, 0.26, 0.24, 0.10, 0.08])
    cust_channels = rng.choice(CHANNELS, size=n_customers, p=[0.36, 0.30, 0.18, 0.16])
    cust_tenure = rng.integers(2, 49, size=n_customers)
    cust_tickets = rng.poisson(1.3, size=n_customers)
    cust_session = np.clip(rng.normal(14.5, 5.2, size=n_customers), 2.0, 40.0).round(1)
    cust_engagement = rng.normal(0.0, 1.0, size=n_customers)

    churn_logit = (
        -1.35
        - 0.032 * cust_tenure
        + 0.48 * cust_tickets
        - 0.11 * cust_session
        - 0.75 * cust_engagement
    )
    churn_prob = 1.0 / (1.0 + np.exp(-churn_logit))
    cust_churned = (rng.random(n_customers) < churn_prob).astype(int)

    weights = np.exp(0.45 * cust_engagement) * np.where(cust_churned == 1, 0.55, 1.25)
    weights /= weights.sum()
    tx_cust_idx = rng.choice(n_customers, size=n_transactions, p=weights)

    start_ts = pd.Timestamp("2024-01-01").value // 10**9
    end_ts = pd.Timestamp("2025-12-31").value // 10**9
    active_end_ts = pd.Timestamp("2025-09-15").value // 10**9

    tx_is_churned = cust_churned[tx_cust_idx]
    max_ts = np.where(tx_is_churned == 1, active_end_ts, end_ts)
    rand_ts = start_ts + (rng.random(n_transactions) * (max_ts - start_ts)).astype(np.int64)
    order_dates = pd.to_datetime(rand_ts, unit="s").normalize()

    tx_categories = rng.choice(CATEGORIES, size=n_transactions, p=[0.28, 0.26, 0.20, 0.14, 0.12])
    tx_payments = rng.choice(PAYMENTS, size=n_transactions, p=[0.44, 0.28, 0.18, 0.10])

    cat_price = {
        "Electronics": 240.0,
        "Home & Living": 125.0,
        "Sports & Outdoors": 95.0,
        "Fashion": 64.0,
        "Beauty & Health": 48.0,
    }
    base_prices = np.array([cat_price[c] for c in tx_categories])
    quantity = rng.choice([1, 2, 3, 4], size=n_transactions, p=[0.62, 0.24, 0.10, 0.04])
    gross_amount = (base_prices * quantity * rng.uniform(0.75, 1.35, size=n_transactions)).round(2)
    discount_pct = np.clip(rng.normal(8.5, 5.0, size=n_transactions), 0.0, 35.0).round(1)
    net_amount = (gross_amount * (1.0 - discount_pct / 100.0)).round(2)

    return_prob = np.where(tx_categories == "Fashion", 0.14, 0.05) + np.where(tx_is_churned == 1, 0.06, 0.0)
    is_returned = rng.random(n_transactions) < return_prob

    df = pd.DataFrame(
        {
            "transaction_id": [f"TX{i:07d}" for i in range(1, n_transactions + 1)],
            "customer_id": cust_ids[tx_cust_idx],
            "order_date": order_dates,
            "region": cust_regions[tx_cust_idx],
            "signup_channel": cust_channels[tx_cust_idx],
            "category": tx_categories,
            "payment_method": tx_payments,
            "quantity": quantity,
            "gross_amount": gross_amount,
            "discount_pct": discount_pct,
            "net_amount": net_amount,
            "is_returned": is_returned,
            "tenure_months": cust_tenure[tx_cust_idx],
            "support_tickets": cust_tickets[tx_cust_idx],
            "session_minutes": cust_session[tx_cust_idx],
            "churned": tx_is_churned,
        }
    )

    miss_idx = rng.choice(df.index, size=int(0.015 * n_transactions), replace=False)
    df.loc[miss_idx, "discount_pct"] = np.nan

    neg_idx = rng.choice(df.index, size=120, replace=False)
    df.loc[neg_idx, "net_amount"] = -df.loc[neg_idx, "net_amount"]

    dup_rows = df.sample(n=1_000, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)
    return df


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = root / "data" / "raw" / "ecommerce_transactions_raw.parquet"
    generated = generate_big_ecommerce_dataset(out)
    print(f"Generated big dataset: {out} ({len(generated):,} rows)")
