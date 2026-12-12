-- DemandLens SQLite Analysis Queries
-- Database: data/processed/demandlens.db (Currency: GBP)

-- Q1: Monthly gross revenue, cancellations, net revenue, orders, and units
-- Shows seasonal peaks across Dec 2009 - Dec 2011 (note: Dec 2011 ends on Dec 9).
WITH monthly_sales AS (
    SELECT
        strftime('%Y-%m', InvoiceDate) AS month,
        COUNT(DISTINCT Invoice) AS orders,
        SUM(Quantity) AS gross_units,
        ROUND(SUM(Revenue), 2) AS gross_revenue_gbp
    FROM sales
    GROUP BY strftime('%Y-%m', InvoiceDate)
),
monthly_cancellations AS (
    SELECT
        strftime('%Y-%m', InvoiceDate) AS month,
        COUNT(DISTINCT Invoice) AS cancel_invoices,
        SUM(Quantity) AS cancelled_units,
        ROUND(SUM(Revenue), 2) AS cancelled_revenue_gbp
    FROM cancellations
    GROUP BY strftime('%Y-%m', InvoiceDate)
)
SELECT
    s.month,
    s.orders,
    s.gross_units,
    s.gross_revenue_gbp,
    COALESCE(c.cancel_invoices, 0) AS cancel_invoices,
    COALESCE(c.cancelled_units, 0) AS cancelled_units,
    COALESCE(c.cancelled_revenue_gbp, 0.0) AS cancelled_revenue_gbp,
    ROUND(s.gross_revenue_gbp + COALESCE(c.cancelled_revenue_gbp, 0.0), 2) AS net_revenue_gbp
FROM monthly_sales s
LEFT JOIN monthly_cancellations c ON s.month = c.month
ORDER BY s.month;

-- Q2: Gross revenue, orders, units, and revenue share (%) by country (Top 15)
-- Highlights concentration in the UK vs international wholesale markets.
WITH country_totals AS (
    SELECT
        Country,
        COUNT(DISTINCT Invoice) AS orders,
        SUM(Quantity) AS units,
        SUM(Revenue) AS revenue_gbp
    FROM sales
    GROUP BY Country
),
overall AS (
    SELECT SUM(revenue_gbp) AS total_revenue_gbp FROM country_totals
)
SELECT
    ct.Country,
    ct.orders,
    ct.units,
    ROUND(ct.revenue_gbp, 2) AS revenue_gbp,
    ROUND(100.0 * ct.revenue_gbp / o.total_revenue_gbp, 2) AS revenue_share_pct
FROM country_totals ct
CROSS JOIN overall o
ORDER BY ct.revenue_gbp DESC
LIMIT 15;

-- Q3: Top 15 products by net weekly revenue (GBP) across complete weeks
-- Uses weekly_sales (Monday-Sunday complete weeks, net of cancellations) joined to product names.
WITH product_names AS (
    SELECT
        StockCode,
        MAX(Description) AS description
    FROM sales
    WHERE Description IS NOT NULL
    GROUP BY StockCode
)
SELECT
    w.StockCode,
    COALESCE(p.description, 'Unknown') AS description,
    SUM(w.units) AS net_units,
    ROUND(SUM(w.revenue), 2) AS net_revenue_gbp,
    COUNT(*) AS active_or_tracked_weeks
FROM weekly_sales w
LEFT JOIN product_names p ON w.StockCode = p.StockCode
GROUP BY w.StockCode, p.description
ORDER BY net_revenue_gbp DESC
LIMIT 15;

-- Q4: Bottom 15 active products by net weekly revenue (GBP) across complete weeks
-- Filters to products with net_revenue_gbp > 0 so true zeroed-out items do not dominate.
WITH product_names AS (
    SELECT
        StockCode,
        MAX(Description) AS description
    FROM sales
    WHERE Description IS NOT NULL
    GROUP BY StockCode
)
SELECT
    w.StockCode,
    COALESCE(p.description, 'Unknown') AS description,
    SUM(w.units) AS net_units,
    ROUND(SUM(w.revenue), 2) AS net_revenue_gbp,
    COUNT(*) AS tracked_weeks
FROM weekly_sales w
LEFT JOIN product_names p ON w.StockCode = p.StockCode
GROUP BY w.StockCode, p.description
HAVING SUM(w.revenue) > 0
ORDER BY net_revenue_gbp ASC
LIMIT 15;

-- Q5: Order value distribution (GBP) across five spend buckets
-- Aggregates line items to the Invoice level first to inspect basket size spread.
WITH order_totals AS (
    SELECT
        Invoice,
        SUM(Revenue) AS order_value_gbp
    FROM sales
    GROUP BY Invoice
),
bucketed AS (
    SELECT
        order_value_gbp,
        CASE
            WHEN order_value_gbp < 50 THEN '< £50'
            WHEN order_value_gbp < 200 THEN '£50 - £200'
            WHEN order_value_gbp < 500 THEN '£200 - £500'
            WHEN order_value_gbp < 1000 THEN '£500 - £1,000'
            ELSE '£1,000+'
        END AS value_bucket,
        CASE
            WHEN order_value_gbp < 50 THEN 1
            WHEN order_value_gbp < 200 THEN 2
            WHEN order_value_gbp < 500 THEN 3
            WHEN order_value_gbp < 1000 THEN 4
            ELSE 5
        END AS bucket_order
    FROM order_totals
)
SELECT
    value_bucket,
    COUNT(*) AS order_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS order_pct,
    ROUND(SUM(order_value_gbp), 2) AS total_revenue_gbp,
    ROUND(AVG(order_value_gbp), 2) AS avg_order_value_gbp
FROM bucketed
GROUP BY value_bucket, bucket_order
ORDER BY bucket_order;

-- Q6: Average order value (AOV in GBP) for the top 10 countries by order volume
-- Compares basket sizes between domestic UK orders and international wholesale buyers.
WITH order_country AS (
    SELECT
        Invoice,
        Country,
        SUM(Revenue) AS order_value_gbp,
        SUM(Quantity) AS order_units
    FROM sales
    GROUP BY Invoice, Country
)
SELECT
    Country,
    COUNT(*) AS orders,
    ROUND(AVG(order_value_gbp), 2) AS avg_order_value_gbp,
    ROUND(AVG(order_units), 1) AS avg_units_per_order,
    ROUND(SUM(order_value_gbp), 2) AS total_revenue_gbp
FROM order_country
GROUP BY Country
ORDER BY orders DESC
LIMIT 10;

-- Q7: Repeat vs one-time customer breakdown (identified Customer IDs only)
-- Measures customer retention and revenue concentration among repeat buyers.
WITH customer_stats AS (
    SELECT
        "Customer ID" AS customer_id,
        COUNT(DISTINCT Invoice) AS order_count,
        SUM(Revenue) AS total_revenue_gbp
    FROM sales
    WHERE "Customer ID" IS NOT NULL
    GROUP BY "Customer ID"
),
segmented AS (
    SELECT
        customer_id,
        order_count,
        total_revenue_gbp,
        CASE
            WHEN order_count = 1 THEN '1 order (One-time)'
            WHEN order_count BETWEEN 2 AND 5 THEN '2 - 5 orders (Repeat)'
            ELSE '6+ orders (Loyal)'
        END AS customer_group,
        CASE
            WHEN order_count = 1 THEN 1
            WHEN order_count BETWEEN 2 AND 5 THEN 2
            ELSE 3
        END AS sort_order
    FROM customer_stats
)
SELECT
    customer_group,
    COUNT(*) AS customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS customer_pct,
    ROUND(SUM(total_revenue_gbp), 2) AS total_revenue_gbp,
    ROUND(100.0 * SUM(total_revenue_gbp) / SUM(SUM(total_revenue_gbp)) OVER (), 2) AS revenue_pct,
    ROUND(AVG(total_revenue_gbp), 2) AS avg_customer_spend_gbp
FROM segmented
GROUP BY customer_group, sort_order
ORDER BY sort_order;

-- Q8: Identified vs missing Customer ID sales coverage
-- Confirms why missing Customer ID rows must stay in forecasting but be excluded from RFM.
SELECT
    CASE
        WHEN "Customer ID" IS NULL THEN 'Missing Customer ID'
        ELSE 'Identified Customer ID'
    END AS customer_status,
    COUNT(*) AS line_items,
    COUNT(DISTINCT Invoice) AS orders,
    SUM(Quantity) AS units,
    ROUND(SUM(Revenue), 2) AS gross_revenue_gbp,
    ROUND(100.0 * SUM(Revenue) / SUM(SUM(Revenue)) OVER (), 2) AS revenue_share_pct
FROM sales
GROUP BY customer_status
ORDER BY gross_revenue_gbp DESC;

-- Q9: Monthly cancellation rate (% of gross revenue and gross units cancelled)
-- Flags months hit by unusually large cancellations (e.g., Jan 2011 and Dec 2011).
WITH monthly_sales AS (
    SELECT
        strftime('%Y-%m', InvoiceDate) AS month,
        SUM(Quantity) AS gross_units,
        SUM(Revenue) AS gross_revenue_gbp
    FROM sales
    GROUP BY strftime('%Y-%m', InvoiceDate)
),
monthly_cancels AS (
    SELECT
        strftime('%Y-%m', InvoiceDate) AS month,
        SUM(ABS(Quantity)) AS cancelled_units,
        SUM(ABS(Revenue)) AS cancelled_revenue_gbp
    FROM cancellations
    GROUP BY strftime('%Y-%m', InvoiceDate)
)
SELECT
    s.month,
    s.gross_units,
    COALESCE(c.cancelled_units, 0) AS cancelled_units,
    ROUND(100.0 * COALESCE(c.cancelled_units, 0) / s.gross_units, 2) AS unit_cancel_rate_pct,
    ROUND(s.gross_revenue_gbp, 2) AS gross_revenue_gbp,
    ROUND(COALESCE(c.cancelled_revenue_gbp, 0.0), 2) AS cancelled_revenue_gbp,
    ROUND(100.0 * COALESCE(c.cancelled_revenue_gbp, 0.0) / s.gross_revenue_gbp, 2) AS revenue_cancel_rate_pct
FROM monthly_sales s
LEFT JOIN monthly_cancels c ON s.month = c.month
ORDER BY s.month;

-- Q10: Top 15 most-cancelled products by cancelled GBP value
-- Compares cancelled units and GBP against gross product sales.
WITH product_cancels AS (
    SELECT
        StockCode,
        MAX(Description) AS description,
        COUNT(*) AS cancel_rows,
        SUM(ABS(Quantity)) AS cancelled_units,
        SUM(ABS(Revenue)) AS cancelled_revenue_gbp
    FROM cancellations
    GROUP BY StockCode
),
product_gross AS (
    SELECT
        StockCode,
        SUM(Quantity) AS gross_units,
        SUM(Revenue) AS gross_revenue_gbp
    FROM sales
    GROUP BY StockCode
)
SELECT
    c.StockCode,
    COALESCE(c.description, 'Unknown') AS description,
    c.cancel_rows,
    c.cancelled_units,
    ROUND(c.cancelled_revenue_gbp, 2) AS cancelled_revenue_gbp,
    COALESCE(g.gross_units, 0) AS gross_units,
    ROUND(COALESCE(g.gross_revenue_gbp, 0.0), 2) AS gross_revenue_gbp
FROM product_cancels c
LEFT JOIN product_gross g ON c.StockCode = g.StockCode
ORDER BY c.cancelled_revenue_gbp DESC
LIMIT 15;
