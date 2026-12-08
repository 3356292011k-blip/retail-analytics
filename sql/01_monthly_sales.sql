-- 订单数与销售额都含缺失客户编号的订单。
-- 净记录金额 = 正向购买金额 + 当期 C 类取消贷记金额；不等于财务净收入。
WITH sales AS (
    SELECT month, COUNT(*) AS orders,
           COUNT(DISTINCT customer_id) AS known_customers,
           SUM(order_amount_gbp) AS gross_purchase_gbp
    FROM orders GROUP BY month
), credits AS (
    SELECT month, -SUM(amount_gbp) AS cancellation_credit_gbp
    FROM line_items WHERE line_type = 'cancellation_credit'
    GROUP BY month
), base AS (
    SELECT m.month, m.is_complete,
           COALESCE(s.orders, 0) AS orders,
           COALESCE(s.known_customers, 0) AS known_customers,
           COALESCE(s.gross_purchase_gbp, 0) AS gross_purchase_gbp,
           COALESCE(c.cancellation_credit_gbp, 0) AS cancellation_credit_gbp,
           s.gross_purchase_gbp / NULLIF(s.orders, 0) AS average_order_gbp
    FROM months m LEFT JOIN sales s USING (month) LEFT JOIN credits c USING (month)
), previous AS (
    SELECT *, LAG(gross_purchase_gbp) OVER (ORDER BY month) AS previous_gross,
              LAG(is_complete) OVER (ORDER BY month) AS previous_complete
    FROM base
)
SELECT month, is_complete, orders, known_customers,
       ROUND(gross_purchase_gbp, 2) AS gross_purchase_gbp,
       ROUND(cancellation_credit_gbp, 2) AS cancellation_credit_gbp,
       ROUND(gross_purchase_gbp - cancellation_credit_gbp, 2) AS net_recorded_gbp,
       ROUND(average_order_gbp, 2) AS average_order_gbp,
       CASE WHEN is_complete = 1 AND previous_complete = 1
            THEN gross_purchase_gbp / NULLIF(previous_gross, 0) - 1.0
       END AS gross_mom_rate
FROM previous ORDER BY month;
