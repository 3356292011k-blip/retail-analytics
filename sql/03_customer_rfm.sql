-- :cutoff 是最后完整月份结束后的次日，避免混入 2011 年 12 月残缺观察。
-- R: 距最近购买天数；F: 购买订单数；M: 正向购买金额（不扣取消）。
SELECT customer_id,
       CAST(julianday(:cutoff) - julianday(date(MAX(invoice_date))) AS INTEGER) AS recency_days,
       COUNT(*) AS frequency,
       ROUND(SUM(order_amount_gbp), 2) AS monetary_gbp
FROM orders
WHERE customer_id IS NOT NULL AND invoice_date < :cutoff
GROUP BY customer_id ORDER BY monetary_gbp DESC;
