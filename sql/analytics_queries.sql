-- DuckDB OLAP Warehouse Queries for Level 3 Big Data Analytics

-- 1. Customer-Level RFM & Behavioral Feature Engineering
CREATE OR REPLACE TABLE customer_features AS
WITH tx_agg AS (
    SELECT
        customer_id,
        ANY_VALUE(region) AS region,
        ANY_VALUE(signup_channel) AS signup_channel,
        MAX(tenure_months) AS tenure_months,
        MAX(support_tickets) AS support_tickets,
        AVG(session_minutes) AS avg_session_minutes,
        COUNT(*) AS frequency,
        SUM(net_amount) AS monetary_value,
        AVG(net_amount) AS avg_order_value,
        AVG(discount_pct) AS avg_discount_pct,
        AVG(CASE WHEN is_returned THEN 1.0 ELSE 0.0 END) AS return_rate,
        DATEDIFF('day', MAX(order_date), DATE '2026-01-01') AS recency_days,
        MAX(churned) AS churned
    FROM clean_transactions
    GROUP BY customer_id
)
SELECT
    *,
    ROUND(monetary_value / GREATEST(tenure_months, 1), 2) AS monthly_spend_velocity
FROM tx_agg;

-- 2. Monthly Revenue & Active Customer KPIs
SELECT
    STRFTIME(order_date, '%Y-%m') AS year_month,
    COUNT(*) AS total_orders,
    COUNT(DISTINCT customer_id) AS active_customers,
    ROUND(SUM(net_amount), 2) AS total_gmv,
    ROUND(AVG(net_amount), 2) AS avg_order_value,
    ROUND(AVG(CASE WHEN is_returned THEN 1.0 ELSE 0.0 END) * 100, 2) AS return_rate_pct
FROM clean_transactions
GROUP BY 1
ORDER BY 1;

-- 3. Category & Region Performance
SELECT
    region,
    category,
    COUNT(*) AS order_count,
    ROUND(SUM(net_amount), 2) AS total_gmv,
    ROUND(AVG(net_amount), 2) AS avg_order_value,
    ROUND(AVG(CASE WHEN is_returned THEN 1.0 ELSE 0.0 END) * 100, 2) AS return_rate_pct
FROM clean_transactions
GROUP BY 1, 2
ORDER BY total_gmv DESC;
