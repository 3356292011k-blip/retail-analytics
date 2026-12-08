-- 首次出现月份不是客户真实获客月份。
-- 回购率 = 同一首次出现组在第 N 月再次购买的已知客户数 / 该组客户数。
-- 已观察且无人购买记 0；不完整月份记 NULL，不能混为一谈。
WITH first_purchase AS (
    SELECT customer_id, MIN(month) AS cohort_month
    FROM orders WHERE customer_id IS NOT NULL GROUP BY customer_id
), cohorts AS (
    SELECT f.cohort_month, m.month_index, COUNT(*) AS cohort_size
    FROM first_purchase f JOIN months m ON f.cohort_month = m.month
    WHERE m.is_complete = 1 GROUP BY f.cohort_month, m.month_index
), activity AS (
    SELECT f.cohort_month, o.month AS activity_month,
           COUNT(DISTINCT o.customer_id) AS active_customers
    FROM orders o JOIN first_purchase f USING (customer_id)
    GROUP BY f.cohort_month, o.month
)
SELECT c.cohort_month, m.month AS activity_month,
       m.month_index - c.month_index AS age_month,
       c.cohort_size,
       CASE WHEN m.is_complete = 1 THEN COALESCE(a.active_customers, 0) END AS active_customers,
       CASE WHEN m.is_complete = 1
            THEN 1.0 * COALESCE(a.active_customers, 0) / c.cohort_size END AS retention_rate
FROM cohorts c JOIN months m ON m.month_index >= c.month_index
LEFT JOIN activity a ON a.cohort_month = c.cohort_month AND a.activity_month = m.month
ORDER BY c.cohort_month, age_month;
