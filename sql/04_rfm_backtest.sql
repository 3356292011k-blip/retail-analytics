-- 时间切分回测：仅使用 :feature_cutoff 之前的购买与取消记录构造客户特征，
-- 并在 [:feature_cutoff, :eval_end) 的完整未来窗口内观察是否回购及未来购买金额。
WITH history_orders AS (
    SELECT customer_id,
           CAST(julianday(:feature_cutoff) - julianday(date(MAX(invoice_date))) AS INTEGER) AS recency_days,
           CAST(julianday(:feature_cutoff) - julianday(date(MIN(invoice_date))) AS INTEGER) AS tenure_days,
           COUNT(*) AS frequency,
           ROUND(SUM(order_amount_gbp), 2) AS monetary_gbp
    FROM orders
    WHERE customer_id IS NOT NULL
      AND invoice_date < :feature_cutoff
    GROUP BY customer_id
),
history_credits AS (
    SELECT customer_id,
           ROUND(-SUM(amount_gbp), 2) AS cancellation_credit_gbp
    FROM line_items
    WHERE customer_id IS NOT NULL
      AND line_type = 'cancellation_credit'
      AND invoice_date < :feature_cutoff
    GROUP BY customer_id
),
future_orders AS (
    SELECT customer_id,
           COUNT(*) AS future_orders,
           ROUND(SUM(order_amount_gbp), 2) AS future_spend_gbp
    FROM orders
    WHERE customer_id IS NOT NULL
      AND invoice_date >= :feature_cutoff
      AND invoice_date < :eval_end
    GROUP BY customer_id
)
SELECT h.customer_id,
       h.recency_days,
       h.tenure_days,
       h.frequency,
       h.monetary_gbp,
       COALESCE(c.cancellation_credit_gbp, 0.0) AS cancellation_credit_gbp,
       ROUND(h.monetary_gbp - COALESCE(c.cancellation_credit_gbp, 0.0), 2) AS net_monetary_gbp,
       COALESCE(f.future_orders, 0) AS future_orders,
       COALESCE(f.future_spend_gbp, 0.0) AS future_spend_gbp,
       CASE WHEN COALESCE(f.future_orders, 0) > 0 THEN 1 ELSE 0 END AS future_repurchase
FROM history_orders h
LEFT JOIN history_credits c ON h.customer_id = c.customer_id
LEFT JOIN future_orders f ON h.customer_id = f.customer_id
ORDER BY h.customer_id;
